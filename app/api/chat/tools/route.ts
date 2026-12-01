import { openapiToFunctions } from "@/lib/openapi-conversion"
import type { OpenAPIData } from "@/lib/openapi-conversion"
import { checkApiKey, getServerProfile } from "@/lib/server/server-chat-helpers"
import { Tables } from "@/supabase/types"
import { ChatSettings } from "@/types"
import { OpenAIStream, StreamingTextResponse } from "ai"
import OpenAI from "openai"
import { ChatCompletionCreateParamsBase } from "openai/resources/chat/completions.mjs"

type RouteParameter = NonNullable<
  OpenAPIData["routes"][number]["parameters"]
>[number]

const isObject = (value: any) =>
  value !== null && typeof value === "object" && !Array.isArray(value)

const getParameterValue = (parsedArgs: any, parameter: RouteParameter) => {
  if (!isObject(parsedArgs)) {
    return undefined
  }

  const containers = [
    parsedArgs[parameter.in],
    parsedArgs.parameters,
    parsedArgs
  ]

  for (const container of containers) {
    if (isObject(container) && container[parameter.name] !== undefined) {
      return container[parameter.name]
    }
  }

  return undefined
}

const encodePathParameter = (value: any, parameter: RouteParameter) => {
  if (Array.isArray(value)) {
    const delimiter =
      parameter.style === "spaceDelimited"
        ? "%20"
        : parameter.style === "pipeDelimited"
          ? "%7C"
          : ","

    return value.map(item => encodeURIComponent(String(item))).join(delimiter)
  }

  if (isObject(value)) {
    return Object.entries(value)
      .map(([key, item]) =>
        parameter.explode
          ? `${encodeURIComponent(key)}=${encodeURIComponent(String(item))}`
          : `${encodeURIComponent(key)},${encodeURIComponent(String(item))}`
      )
      .join(",")
  }

  return encodeURIComponent(String(value))
}

const buildPath = (
  pathTemplate: string,
  parsedArgs: any,
  parameters: RouteParameter[]
) => {
  let path = pathTemplate

  for (const parameter of parameters.filter(
    parameter => parameter.in === "path"
  )) {
    const value = getParameterValue(parsedArgs, parameter)
    if (value === undefined || value === null) {
      throw new Error(`Path parameter ${parameter.name} was not provided`)
    }

    const encodedValue = encodePathParameter(value, parameter)
    path = path
      .split(`{${parameter.name}}`)
      .join(encodedValue)
      .split(`:${parameter.name}`)
      .join(encodedValue)
  }

  return path
}

const buildQueryString = (parsedArgs: any, parameters: RouteParameter[]) => {
  const queryParts: string[] = []

  for (const parameter of parameters.filter(
    parameter => parameter.in === "query"
  )) {
    const value = getParameterValue(parsedArgs, parameter)
    if (value === undefined || value === null) {
      continue
    }

    const name = encodeURIComponent(parameter.name)

    if (Array.isArray(value)) {
      const encodedValues = value.map(item => encodeURIComponent(String(item)))

      if (parameter.style === "spaceDelimited") {
        queryParts.push(`${name}=${encodedValues.join("%20")}`)
      } else if (parameter.style === "pipeDelimited") {
        queryParts.push(`${name}=${encodedValues.join("%7C")}`)
      } else if (parameter.explode) {
        for (const encodedValue of encodedValues) {
          queryParts.push(`${name}=${encodedValue}`)
        }
      } else {
        queryParts.push(`${name}=${encodedValues.join(",")}`)
      }
    } else if (isObject(value) && parameter.style === "deepObject") {
      for (const [key, item] of Object.entries(value)) {
        const encodedKey = encodeURIComponent(`[${key}]`)
        queryParts.push(
          `${name}${encodedKey}=${encodeURIComponent(String(item))}`
        )
      }
    } else {
      queryParts.push(`${name}=${encodeURIComponent(String(value))}`)
    }
  }

  return queryParts.join("&")
}

const getBodyContent = (parsedArgs: any, parameters: RouteParameter[]) => {
  if (isObject(parsedArgs) && parsedArgs.requestBody !== undefined) {
    return parsedArgs.requestBody
  }

  if (!isObject(parsedArgs)) {
    return parsedArgs
  }

  const body: any = { ...parsedArgs }
  delete body.path
  delete body.query
  delete body.parameters
  delete body.requestBody

  for (const parameter of parameters) {
    delete body[parameter.name]
  }

  return body
}

export async function POST(request: Request) {
  const json = await request.json()
  const { chatSettings, messages, selectedTools } = json as {
    chatSettings: ChatSettings
    messages: any[]
    selectedTools: Tables<"tools">[]
  }

  try {
    const profile = await getServerProfile()

    checkApiKey(profile.openai_api_key, "OpenAI")

    const openai = new OpenAI({
      apiKey: profile.openai_api_key || "",
      organization: profile.openai_organization_id
    })

    let allTools: OpenAI.Chat.Completions.ChatCompletionTool[] = []
    let allRouteMaps = {}
    let schemaDetails = []

    for (const selectedTool of selectedTools) {
      try {
        const convertedSchema = await openapiToFunctions(
          JSON.parse(selectedTool.schema as string)
        )
        const tools = convertedSchema.functions || []
        allTools = allTools.concat(tools)

        const routeMap = convertedSchema.routes.reduce(
          (map: Record<string, string>, route) => {
            map[route.path.replace(/{(\w+)}/g, ":$1")] = route.operationId
            return map
          },
          {}
        )

        allRouteMaps = { ...allRouteMaps, ...routeMap }

        schemaDetails.push({
          title: convertedSchema.info.title,
          description: convertedSchema.info.description,
          url: convertedSchema.info.server,
          headers: selectedTool.custom_headers,
          routeMap,
          requestInBody: convertedSchema.routes[0].requestInBody,
          routes: convertedSchema.routes
        })
      } catch (error: any) {
        console.error("Error converting schema", error)
      }
    }

    const firstResponse = await openai.chat.completions.create({
      model: chatSettings.model as ChatCompletionCreateParamsBase["model"],
      messages,
      tools: allTools.length > 0 ? allTools : undefined
    })

    const message = firstResponse.choices[0].message
    messages.push(message)
    const toolCalls = message.tool_calls || []

    if (toolCalls.length === 0) {
      return new Response(message.content, {
        headers: {
          "Content-Type": "application/json"
        }
      })
    }

    if (toolCalls.length > 0) {
      for (const toolCall of toolCalls) {
        const functionCall = toolCall.function
        const functionName = functionCall.name
        const argumentsString = toolCall.function.arguments.trim()
        const parsedArgs = JSON.parse(argumentsString)

        // Find the schema detail that contains the function name
        const schemaDetail = schemaDetails.find(
          detail =>
            detail.routes?.some(
              (route: OpenAPIData["routes"][number]) =>
                route.operationId === functionName
            ) || Object.values(detail.routeMap).includes(functionName)
        )

        if (!schemaDetail) {
          throw new Error(`Function ${functionName} not found in any schema`)
        }

        const route = schemaDetail.routes?.find(
          (route: OpenAPIData["routes"][number]) =>
            route.operationId === functionName
        )

        const pathTemplate =
          route?.path ??
          Object.keys(schemaDetail.routeMap).find(
            key => schemaDetail.routeMap[key] === functionName
          )

        if (!pathTemplate) {
          throw new Error(`Path for function ${functionName} not found`)
        }

        const parameters: RouteParameter[] =
          route?.parameters ??
          Object.keys(parsedArgs.parameters || {}).map(paramName => ({
            name: paramName,
            in: pathTemplate.includes(`{${paramName}}`) ? "path" : "query",
            location: pathTemplate.includes(`{${paramName}}`)
              ? "path"
              : "query",
            required: false,
            style: "form",
            explode: true,
            schema: {}
          }))

        const path = buildPath(pathTemplate, parsedArgs, parameters)

        if (!path) {
          throw new Error(`Path for function ${functionName} not found`)
        }

        // Determine if the request should be in the body or as a query
        const isRequestInBody = !!route?.requestInBody
        const requestMethod = (
          route?.method ?? (isRequestInBody ? "post" : "get")
        ).toUpperCase()
        let data = {}

        if (isRequestInBody) {
          let headers: Record<string, string> = {}

          // Check if custom headers are set
          const customHeaders = schemaDetail.headers // Moved this line up to the loop
          // Check if custom headers are set and are of type string
          if (customHeaders && typeof customHeaders === "string") {
            let parsedCustomHeaders = JSON.parse(customHeaders) as Record<
              string,
              string
            >

            headers = parsedCustomHeaders
          }

          if (!headers["Content-Type"] && !headers["content-type"]) {
            headers["Content-Type"] = "application/json"
          }

          const queryString = buildQueryString(parsedArgs, parameters)
          const fullUrl =
            schemaDetail.url + path + (queryString ? "?" + queryString : "")

          const bodyContent = getBodyContent(parsedArgs, parameters)

          const requestInit = {
            method: requestMethod,
            headers,
            body: JSON.stringify(bodyContent)
          }

          const response = await fetch(fullUrl, requestInit)

          if (!response.ok) {
            data = {
              error: response.statusText
            }
          } else {
            data = await response.json()
          }
        } else {
          // If the type is set to query
          const queryParams = buildQueryString(parsedArgs, parameters)
          const fullUrl =
            schemaDetail.url + path + (queryParams ? "?" + queryParams : "")

          let headers = {}

          // Check if custom headers are set
          const customHeaders = schemaDetail.headers
          if (customHeaders && typeof customHeaders === "string") {
            headers = JSON.parse(customHeaders)
          }

          const response = await fetch(fullUrl, {
            method: requestMethod,
            headers: headers
          })

          if (!response.ok) {
            data = {
              error: response.statusText
            }
          } else {
            data = await response.json()
          }
        }

        messages.push({
          tool_call_id: toolCall.id,
          role: "tool",
          name: functionName,
          content: JSON.stringify(data)
        })
      }
    }

    const secondResponse = await openai.chat.completions.create({
      model: chatSettings.model as ChatCompletionCreateParamsBase["model"],
      messages,
      stream: true
    })

    const stream = OpenAIStream(secondResponse)

    return new StreamingTextResponse(stream)
  } catch (error: any) {
    console.error(error)
    const errorMessage = error.error?.message || "An unexpected error occurred"
    const errorCode = error.status || 500
    return new Response(JSON.stringify({ message: errorMessage }), {
      status: errorCode
    })
  }
}
