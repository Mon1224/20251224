<template>
  <div class="auth">
    <h2>AgentHub 登录</h2>
    <p class="muted">AI 智能体应用与 Token 资源平台</p>
    <input v-model="phone" placeholder="手机号（如 13800000000 为管理员）" maxlength="11" />
    <div class="row" style="margin-bottom:12px">
      <input v-model="code" placeholder="验证码" style="flex:1" />
      <button class="ghost" :disabled="sending" @click="sendCode">获取验证码</button>
    </div>
    <button :disabled="loading" @click="submit">登录 / 自动注册</button>
    <p v-if="msg" :class="ok ? 'success' : 'error'" style="margin-top:12px">{{ msg }}</p>
    <p class="muted" style="margin-top:14px">
      提示：验证码会写入 Redis（login:code:手机号）并输出到后端日志。
    </p>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import http from '../api/http'
import { useAuthStore } from '../stores/auth'

const phone = ref('')
const code = ref('')
const loading = ref(false)
const sending = ref(false)
const msg = ref('')
const ok = ref(false)
const router = useRouter()
const auth = useAuthStore()

async function sendCode() {
  if (!/^1\d{10}$/.test(phone.value)) {
    msg.value = '请输入正确的手机号'
    ok.value = false
    return
  }
  sending.value = true
  try {
    await http.post('/user/code', null, { params: { phone: phone.value } })
    msg.value = '验证码已发送，请查看后端日志或 Redis（login:code:' + phone.value + '）'
    ok.value = true
  } catch (e) {
    msg.value = e.message
    ok.value = false
  } finally {
    sending.value = false
  }
}

async function submit() {
  loading.value = true
  msg.value = ''
  try {
    await auth.login(phone.value, code.value)
    router.push('/market')
  } catch (e) {
    msg.value = e.message
    ok.value = false
  } finally {
    loading.value = false
  }
}
</script>
