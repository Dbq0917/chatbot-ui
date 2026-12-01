import { encode } from "gpt-tokenizer"
import { buildFinalMessages } from "@/lib/build-prompt"
import { ChatMessage, ChatPayload, MessageImage } from "@/types"
import { Tables } from "@/supabase/types"

const buildMessage = (
  role: "user" | "assistant" | "system",
  content: string,
  sequenceNumber: number,
  fileItems: string[] = [],
  imagePaths: string[] = []
): ChatMessage => ({
  message: {
    chat_id: "chat-1",
    assistant_id: null,
    content,
    created_at: "",
    id: `message-${sequenceNumber}`,
    image_paths: imagePaths,
    model: "gpt-4",
    role,
    sequence_number: sequenceNumber,
    updated_at: "",
    user_id: ""
  } as Tables<"messages">,
  fileItems
})

const buildFileItem = (id: string, content: string): Tables<"file_items"> =>
  ({
    id,
    content,
    created_at: "",
    file_id: "file-1",
    local_embedding: null,
    openai_embedding: null,
    sharing: "private",
    tokens: encode(content).length,
    updated_at: null,
    user_id: ""
  }) as Tables<"file_items">

const fourTurnHistory: ChatMessage[] = [
  buildMessage("user", "第一轮用户问题", 0),
  buildMessage("assistant", "第一轮助手回答", 1),
  buildMessage("user", "第二轮用户问题", 2),
  buildMessage("assistant", "第二轮助手回答", 3),
  buildMessage("user", "第三轮用户问题", 4),
  buildMessage("assistant", "第三轮助手回答", 5),
  buildMessage("user", "第四轮用户问题", 6, ["source-1", "source-2"]),
  buildMessage("assistant", "", 7)
]

const chatFileItems: Tables<"file_items">[] = [
  buildFileItem("source-1", "第一段知识库片段内容：退货政策支持七天无理由。"),
  buildFileItem("source-2", "第二段知识库片段内容：会员订单享有免运费权益。")
]

const basePayload: ChatPayload = {
  chatSettings: {
    model: "gpt-4",
    prompt: "你是一个严谨的客服助手。",
    temperature: 0.5,
    contextLength: 4096,
    includeProfileContext: true,
    includeWorkspaceInstructions: true,
    embeddingsProvider: "openai"
  },
  workspaceInstructions: "回答必须引用知识库来源。",
  chatMessages: fourTurnHistory,
  assistant: null,
  messageFileItems: [],
  chatFileItems
}

const profile = {
  profile_context: "用户是会员用户，偏好简短回答。"
} as Tables<"profiles">

const getText = (message: { content: unknown }): string =>
  typeof message.content === "string"
    ? message.content
    : (message.content as Array<{ type: string; text?: string }>).find(
        part => part.type === "text"
      )?.text || ""

describe("buildFinalMessages", () => {
  it("把系统说明、长期记忆、来源和历史放进同一本 token 账", async () => {
    const messages = await buildFinalMessages(basePayload, profile, [])

    expect(messages[0].role).toBe("system")
    expect(messages[0].content).toContain("你是一个严谨的客服助手。")
    expect(messages[0].content).toContain("回答必须引用知识库来源。")
    expect(messages[0].content).toContain("用户是会员用户")

    const totalTokens = messages.reduce(
      (total, message) => total + encode(JSON.stringify(message)).length,
      0
    )

    expect(totalTokens).toBeLessThan(basePayload.chatSettings.contextLength)
  })

  it("把来源贴在拥有它的那一轮用户消息上，而不是上一条消息", async () => {
    const messages = await buildFinalMessages(basePayload, profile, [])

    const sourceOwnerIndex = messages.findIndex(message =>
      getText(message).includes("<BEGIN SOURCE>")
    )

    expect(sourceOwnerIndex).toBeGreaterThan(0)
    expect(messages[sourceOwnerIndex].role).toBe("user")
    expect(getText(messages[sourceOwnerIndex])).toContain("第四轮用户问题")
    expect(getText(messages[sourceOwnerIndex])).toContain(
      "第一段知识库片段内容"
    )
    expect(getText(messages[sourceOwnerIndex])).toContain(
      "第二段知识库片段内容"
    )

    const previousMessage = messages[sourceOwnerIndex - 1]
    expect(getText(previousMessage)).not.toContain("<BEGIN SOURCE>")
  })

  it("当前轮新检索到的来源追加到最新用户消息", async () => {
    const payload: ChatPayload = {
      ...basePayload,
      messageFileItems: [
        buildFileItem("source-3", "第三段知识库片段内容：节假日发货顺延。")
      ]
    }

    const messages = await buildFinalMessages(payload, profile, [])
    const latestUserMessage = messages
      .filter(message => message.role === "user")
      .pop()!

    expect(getText(latestUserMessage)).toContain("第四轮用户问题")
    expect(getText(latestUserMessage)).toContain("第三段知识库片段内容")
  })

  it("预算不足时先截来源并加标注，同时保住最新用户消息", async () => {
    const historyOnlyPayload: ChatPayload = {
      ...basePayload,
      chatMessages: fourTurnHistory.filter(
        message => !message.fileItems.includes("source-1")
      ),
      chatFileItems: []
    }

    const historyOnlyMessages = await buildFinalMessages(
      historyOnlyPayload,
      profile,
      []
    )

    const historyOnlyTokens = historyOnlyMessages.reduce(
      (total, message) => total + encode(JSON.stringify(message)).length,
      0
    )

    const payload: ChatPayload = {
      ...basePayload,
      chatSettings: {
        ...basePayload.chatSettings,
        // Enough for history alone, but not for history plus both sources.
        contextLength: historyOnlyTokens + 40
      }
    }

    const messages = await buildFinalMessages(payload, profile, [])

    const noteMessage = messages.find(
      message =>
        message.role === "system" &&
        getText(message).includes("retrieved sources were removed")
    )

    expect(noteMessage).toBeDefined()

    const latestUserMessage = messages
      .filter(message => message.role === "user")
      .pop()!
    expect(getText(latestUserMessage)).toContain("第四轮用户问题")

    expect(
      messages.some(message => getText(message).includes("<BEGIN SOURCE>"))
    ).toBe(false)
  })

  it("仍然放不下时裁掉最老的历史并标注，最新用户消息不丢", async () => {
    // Build a package that contains only the last user message with no
    // sources, and use its size to derive a budget that cannot fit the full
    // four-turn history.
    const latestTurnOnly: ChatMessage[] = [
      buildMessage("user", "第四轮用户问题", 6)
    ]
    const recentPayload: ChatPayload = {
      ...basePayload,
      chatMessages: latestTurnOnly,
      chatFileItems: []
    }

    const recentBuiltMessages = await buildFinalMessages(
      recentPayload,
      profile,
      []
    )

    const recentTokens = recentBuiltMessages.reduce(
      (total, message) => total + encode(JSON.stringify(message)).length,
      0
    )

    const payload: ChatPayload = {
      ...basePayload,
      chatSettings: {
        ...basePayload.chatSettings,
        // Only the final user message fits; everything older is dropped.
        contextLength: recentTokens + 20
      }
    }

    const messages = await buildFinalMessages(payload, profile, [])

    expect(
      messages.some(message =>
        getText(message).includes("earlier conversation history was removed")
      )
    ).toBe(true)

    const latestUserMessage = messages
      .filter(message => message.role === "user")
      .pop()!
    expect(getText(latestUserMessage)).toContain("第四轮用户问题")

    expect(
      messages.some(message => getText(message).includes("第一轮用户问题"))
    ).toBe(false)
  })

  it("图片计入统一预算，消息以多模态结构输出", async () => {
    const dataUrl =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

    const chatImages: MessageImage[] = [
      {
        messageId: "message-6",
        path: "image-path-1",
        base64: dataUrl,
        url: "",
        file: null
      }
    ]

    const payload: ChatPayload = {
      ...basePayload,
      chatMessages: [
        ...fourTurnHistory.slice(0, 6),
        buildMessage("user", "带图片的最新问题", 6, [], ["image-path-1"])
      ]
    }

    const messages = await buildFinalMessages(payload, profile, chatImages)
    const latestUserMessage = messages[messages.length - 1]

    expect(Array.isArray(latestUserMessage.content)).toBe(true)
    const content = latestUserMessage.content as Array<{
      type: string
      image_url?: { url: string }
    }>
    expect(content.some(part => part.type === "image_url")).toBe(true)
    expect(
      content.some(
        part => part.type === "image_url" && part.image_url?.url === dataUrl
      )
    ).toBe(true)
  })

  it("输出整体不超过上下文上限（系统+来源+历史共享预算）", async () => {
    const messages = await buildFinalMessages(basePayload, profile, [])

    const totalTokens = messages.reduce(
      (total, message) => total + encode(JSON.stringify(message)).length,
      0
    )

    expect(totalTokens).toBeLessThanOrEqual(
      basePayload.chatSettings.contextLength
    )
  })
})
