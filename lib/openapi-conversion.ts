import $RefParser from "@apidevtools/json-schema-ref-parser"

interface OpenAPIParameter {
  name: string
  in?: string
  description?: string
  required?: boolean
  style?: string
  explode?: boolean
  schema?: any
}

interface OpenAPIRouteParameter {
  name: string
  in: string
  location: string
  required: boolean
  style: string
  explode: boolean
  schema: any
}

interface OpenAPIRoute {
  path: string
  method: string
  operationId: string
  requestInBody?: boolean
  parameters?: OpenAPIRouteParameter[]
}

export interface OpenAPIData {
  info: {
    title: string
    description: string
    server: string
  }
  routes: OpenAPIRoute[]
  functions: any
}

const HTTP_METHODS = new Set([
  "get",
  "put",
  "post",
  "delete",
  "options",
  "head",
  "patch",
  "trace"
])

const isObject = (value: any): value is Record<string, any> =>
  value !== null && typeof value === "object" && !Array.isArray(value)

const mergeSchemaValues = (left: any, right: any) => {
  if (left === undefined) {
    return right
  }
  if (right === undefined) {
    return left
  }
  if (!isObject(left) || !isObject(right)) {
    return right
  }
  return mergeSchemas(left, right)
}

const mergeSchemas = (left: any, right: any): any => {
  if (!isObject(left)) {
    return right
  }
  if (!isObject(right)) {
    return left
  }

  const result: any = { ...left }

  for (const [key, value] of Object.entries(right)) {
    if (key === "properties" && isObject(value)) {
      const leftProperties = isObject(result.properties)
        ? result.properties
        : {}
      const mergedProperties: any = { ...leftProperties }

      for (const [name, property] of Object.entries(value)) {
        mergedProperties[name] = mergeSchemaValues(
          mergedProperties[name],
          property
        )
      }

      result.properties = mergedProperties
    } else if (key === "required" && Array.isArray(value)) {
      const existing = Array.isArray(result.required) ? result.required : []
      result.required = Array.from(new Set([...existing, ...value]))
    } else if (key === "items" && isObject(value) && isObject(result.items)) {
      result.items = mergeSchemas(result.items, value)
    } else {
      result[key] = value
    }
  }

  return result
}

const mergeComposedSchema = (
  schema: any,
  seen = new WeakSet<object>()
): any => {
  if (!isObject(schema)) {
    return schema
  }

  if (seen.has(schema)) {
    return {}
  }
  seen.add(schema)

  const { allOf, oneOf, anyOf, ...rest } = schema
  let result: any = { ...rest }

  if (isObject(result.properties)) {
    const properties: any = {}
    for (const [name, property] of Object.entries(result.properties)) {
      properties[name] = mergeComposedSchema(property, seen)
    }
    result.properties = properties
  }

  if (isObject(result.items)) {
    result.items = mergeComposedSchema(result.items, seen)
  }

  if (Array.isArray(allOf)) {
    for (const part of allOf) {
      result = mergeSchemas(result, mergeComposedSchema(part, seen))
    }
  }

  if (Array.isArray(oneOf)) {
    result.oneOf = oneOf.map(part => mergeComposedSchema(part, seen))
  }

  if (Array.isArray(anyOf)) {
    result.anyOf = anyOf.map(part => mergeComposedSchema(part, seen))
  }

  seen.delete(schema)
  return result
}

const getParameterStyle = (param: OpenAPIParameter) => {
  if (param.style) {
    return param.style
  }

  return param.in === "path" || param.in === "header" ? "simple" : "form"
}

const getParameterExplode = (param: OpenAPIParameter) => {
  if (typeof param.explode === "boolean") {
    return param.explode
  }

  return getParameterStyle(param) === "form"
}

const getParameterProperty = (param: OpenAPIParameter) => {
  const schema = mergeComposedSchema(param.schema || {})
  const property: any = { ...schema }

  if (param.description && !property.description) {
    property.description = param.description
  }

  property.in = param.in
  property.required = !!param.required
  property.style = getParameterStyle(param)
  property.explode = getParameterExplode(param)

  return property
}

const mergeParameters = (
  inherited: OpenAPIParameter[],
  operation: OpenAPIParameter[]
) => {
  const parameters = new Map<string, OpenAPIParameter>()

  for (const param of [...inherited, ...operation]) {
    if (!param?.name || !param?.in) {
      continue
    }
    parameters.set(`${param.in}:${param.name}`, param)
  }

  return Array.from(parameters.values())
}

export const validateOpenAPI = async (openapiSpec: any) => {
  let spec = openapiSpec

  try {
    spec = await $RefParser.dereference(openapiSpec)
  } catch {
    spec = openapiSpec
  }

  if (!spec.info) {
    throw new Error("('info'): field required")
  }

  if (!spec.info.title) {
    throw new Error("('info', 'title'): field required")
  }

  if (!spec.info.version) {
    throw new Error("('info', 'version'): field required")
  }

  if (!spec.servers || !spec.servers.length || !spec.servers[0].url) {
    throw new Error("Could not find a valid URL in `servers`")
  }

  if (!spec.paths || Object.keys(spec.paths).length === 0) {
    throw new Error("No paths found in the OpenAPI spec")
  }

  Object.keys(spec.paths).forEach(path => {
    if (!path.startsWith("/")) {
      throw new Error(`Path ${path} does not start with a slash; skipping`)
    }
  })

  const operations = Object.values(spec.paths).flatMap((pathItem: any) =>
    Object.entries(pathItem)
      .filter(([method]) => HTTP_METHODS.has(method))
      .map(([, operation]) => operation)
  )

  if (operations.some((operation: any) => !operation.operationId)) {
    throw new Error("Some methods are missing operationId")
  }

  if (
    operations.some(
      (operation: any) =>
        operation.requestBody && !operation.requestBody.content
    )
  ) {
    throw new Error(
      "Some methods with a requestBody are missing requestBody.content"
    )
  }

  if (
    operations.some((operation: any) => {
      if (operation.requestBody?.content?.["application/json"]?.schema) {
        const bodySchema = mergeComposedSchema(
          operation.requestBody.content["application/json"].schema
        )
        return (
          !bodySchema.properties ||
          Object.keys(bodySchema.properties).length === 0
        )
      }

      return false
    })
  ) {
    throw new Error("Some object schemas are missing properties")
  }
}

export const openapiToFunctions = async (
  openapiSpec: any
): Promise<OpenAPIData> => {
  let specRoot = openapiSpec

  try {
    specRoot = await $RefParser.dereference(openapiSpec)
  } catch {
    specRoot = openapiSpec
  }

  const functions: any[] = [] // Define a proper type for function objects
  const routes: OpenAPIRoute[] = []

  for (const [path, methods] of Object.entries(specRoot.paths)) {
    if (typeof methods !== "object" || methods === null) {
      continue
    }

    const pathItem = methods as Record<string, any>
    const inheritedParameters: OpenAPIParameter[] = Array.isArray(
      pathItem.parameters
    )
      ? pathItem.parameters
      : []

    for (const [method, specWithRef] of Object.entries(pathItem)) {
      if (!HTTP_METHODS.has(method)) {
        continue
      }

      let spec: any = specWithRef
      try {
        spec = await $RefParser.dereference(specWithRef)
      } catch {
        spec = specWithRef
      }

      const functionName = spec.operationId
      const desc = spec.description || spec.summary || ""

      const schema: { type: string; properties: any; required?: string[] } = {
        type: "object",
        properties: {}
      }

      const requiredProperties: string[] = []
      const parameters = mergeParameters(
        inheritedParameters,
        Array.isArray(spec.parameters) ? spec.parameters : []
      )
      const pathProperties: any = {}
      const queryProperties: any = {}
      const requiredPathProperties: string[] = []
      const requiredQueryProperties: string[] = []

      for (const param of parameters) {
        const property = getParameterProperty(param)

        schema.properties[param.name] = property

        if (param.required) {
          requiredProperties.push(param.name)
        }

        if (param.in === "path") {
          pathProperties[param.name] = property
          if (param.required) {
            requiredPathProperties.push(param.name)
          }
        } else if (param.in === "query") {
          queryProperties[param.name] = property
          if (param.required) {
            requiredQueryProperties.push(param.name)
          }
        }
      }

      if (Object.keys(pathProperties).length > 0) {
        schema.properties.path = {
          type: "object",
          properties: pathProperties,
          required: requiredPathProperties
        }
      }

      if (Object.keys(queryProperties).length > 0) {
        schema.properties.query = {
          type: "object",
          properties: queryProperties,
          required: requiredQueryProperties
        }
      }

      const rawReqBody = spec.requestBody?.content?.["application/json"]?.schema
      const reqBody = rawReqBody ? mergeComposedSchema(rawReqBody) : undefined

      if (reqBody) {
        schema.properties.requestBody = reqBody
        if (spec.requestBody?.required) {
          requiredProperties.push("requestBody")
        }
      }

      if (requiredProperties.length > 0) {
        schema.required = requiredProperties
      }

      functions.push({
        type: "function",
        function: {
          name: functionName,
          description: desc,
          parameters: schema
        }
      })

      // Determine if the request should be in the body based on the presence of requestBody
      const requestInBody = !!spec.requestBody

      routes.push({
        path,
        method,
        operationId: functionName,
        requestInBody, // Include this flag in the route information
        parameters: parameters.map(param => ({
          name: param.name,
          in: param.in as string,
          location: param.in as string,
          required: !!param.required,
          style: getParameterStyle(param),
          explode: getParameterExplode(param),
          schema: mergeComposedSchema(param.schema || {})
        }))
      })
    }
  }

  return {
    info: {
      title: specRoot.info.title,
      description: specRoot.info.description,
      server: specRoot.servers[0].url
    },
    routes,
    functions
  }
}
