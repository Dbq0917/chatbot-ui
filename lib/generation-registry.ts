import { ChatMessage } from "@/types"

export type BackgroundGenerationBehavior = "continue" | "cancel"

export interface GenerationHandle {
  id: string
  // null means the generation belongs to the not-yet-created chat draft
  chatId: string | null
  controller: AbortController
  tempUserMessage: ChatMessage | null
  tempAssistantMessage: ChatMessage | null
  isRegeneration: boolean
  fullText: string
  firstTokenReceived: boolean
  streamDone: boolean
  interrupted: boolean
}

type Listener = () => void

const handles = new Map<string, GenerationHandle>()
const listeners = new Set<Listener>()

// The chat the user is currently looking at (null = new chat draft screen)
let viewingChatId: string | null = null

const notify = () => listeners.forEach(listener => listener())

export const generationRegistry = {
  add(handle: GenerationHandle) {
    handles.set(handle.id, handle)
    notify()
  },

  remove(handleId: string) {
    if (handles.delete(handleId)) notify()
  },

  // Call after mutating handle metadata that observers derive state from
  update() {
    notify()
  },

  list(): GenerationHandle[] {
    return [...handles.values()]
  },

  forChat(chatId: string | null): GenerationHandle | undefined {
    return [...handles.values()].find(handle => handle.chatId === chatId)
  },

  streamingForChat(chatId: string | null): GenerationHandle | undefined {
    return [...handles.values()].find(
      handle => handle.chatId === chatId && !handle.streamDone
    )
  },

  abortForChat(chatId: string | null) {
    const handle = generationRegistry.streamingForChat(chatId)
    handle?.controller.abort()
  },

  // Abort every still-streaming generation except the one belonging to
  // the chat that is now being viewed
  abortOthers(currentChatId: string | null) {
    handles.forEach(handle => {
      if (handle.chatId !== currentChatId && !handle.streamDone) {
        handle.controller.abort()
      }
    })
  },

  setViewingChatId(chatId: string | null) {
    viewingChatId = chatId
  },

  getViewingChatId(): string | null {
    return viewingChatId
  },

  isViewing(chatId: string | null): boolean {
    return viewingChatId === chatId
  },

  subscribe(listener: Listener): () => void {
    listeners.add(listener)
    return () => listeners.delete(listener)
  }
}
