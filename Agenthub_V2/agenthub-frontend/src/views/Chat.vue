<template>
  <div>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <div>
          <h3 style="margin-bottom:4px">{{ agent.name || '会话' }}</h3>
          <div class="muted">{{ agent.introduce }}</div>
        </div>
        <span class="tag" :class="agent.isSystem === 1 ? 'green' : ''">
          {{ agent.isSystem === 1 ? '平台助手（免费）' : '模型 ' + (agent.model || '-') }}
        </span>
      </div>
    </div>

    <div class="card">
      <div ref="box" class="chat-box">
        <div v-for="(m, i) in messages" :key="i" class="msg" :class="m.role === 'me' ? 'me' : ''">
          <div class="bubble">{{ m.text }}</div>
        </div>
        <div v-if="pending" class="muted">AI 正在思考…</div>
      </div>
      <div class="row" style="margin-top:12px">
        <textarea v-model="input" placeholder="输入问题，Enter 发送，Shift+Enter 换行" @keydown.enter.exact.prevent="send" />
        <button :disabled="pending || !input.trim()" @click="send">发送</button>
      </div>
      <p v-if="error" class="error">{{ error }}</p>
      <p v-if="lastCost !== null" class="muted">本次消耗额度：{{ lastCost }}</p>
    </div>
  </div>
</template>

<script setup>
import { nextTick, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import http from '../api/http'

const route = useRoute()
const agentId = route.params.agentId
const agent = ref({})
const sessionId = ref(null)
const messages = ref([])
const input = ref('')
const pending = ref(false)
const error = ref('')
const lastCost = ref(null)
const box = ref(null)

async function init() {
  try {
    agent.value = await http.get('/agent/' + agentId)
    sessionId.value = await http.post('/ai/session', null, { params: { agentId } })
  } catch (e) {
    error.value = e.message
  }
}

async function send() {
  if (!input.value.trim() || !sessionId.value) return
  const prompt = input.value.trim()
  messages.value.push({ role: 'me', text: prompt })
  input.value = ''
  pending.value = true
  error.value = ''
  lastCost.value = null
  await scroll()
  try {
    const taskId = await http.post('/ai/task', {
      sessionId: sessionId.value,
      prompt,
      idempotencyKey: 'web-' + Date.now() + '-' + Math.random().toString(16).slice(2)
    })
    const task = await waitTask(taskId)
    if (task && task.status === 3) {
      messages.value.push({ role: 'ai', text: task.result || '' })
      lastCost.value = task.quotaCost
    } else {
      messages.value.push({ role: 'ai', text: '任务失败：' + ((task && task.errorMessage) || '未知错误') })
    }
  } catch (e) {
    error.value = e.message
    messages.value.push({ role: 'ai', text: '提交失败：' + e.message })
  } finally {
    pending.value = false
    await scroll()
  }
}

async function waitTask(taskId) {
  for (let i = 0; i < 240; i++) {
    const task = await http.get('/ai/task/' + taskId)
    if (task && [3, 4, 5].includes(task.status)) return task
    await new Promise((r) => setTimeout(r, 600))
  }
  return null
}

async function scroll() {
  await nextTick()
  if (box.value) box.value.scrollTop = box.value.scrollHeight
}

onMounted(init)
</script>
