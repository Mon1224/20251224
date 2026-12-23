<template>
  <div class="app">
    <aside class="sidebar">
      <div class="brand">AgentHub</div>
      <router-link to="/market">Agent 市场</router-link>
      <router-link to="/workbench">我的工作台</router-link>
      <router-link to="/store">Token 商城</router-link>
      <router-link to="/orders">我的订单</router-link>
      <router-link to="/wallet">额度钱包</router-link>
      <router-link to="/knowledge">知识库</router-link>
      <router-link to="/community">工作流社区</router-link>
      <router-link to="/notifications">消息通知</router-link>
      <router-link v-if="auth.isAdmin" to="/admin">管理后台</router-link>
      <div style="margin-top:auto; padding-top:14px">
        <div class="muted" style="color:#9ca3af">{{ auth.user?.nickName || '未登录' }}</div>
        <button class="ghost small" style="margin-top:8px" @click="logout">退出登录</button>
      </div>
    </aside>
    <main class="main">
      <div class="topbar">
        <h1>{{ title }}</h1>
        <div class="row">
          <router-link to="/wallet" class="tag green">额度钱包</router-link>
        </div>
      </div>
      <router-view />
    </main>
  </div>
</template>

<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const auth = useAuthStore()
const route = useRoute()
const router = useRouter()
const titles = {
  market: 'Agent 市场',
  workbench: '我的工作台',
  store: 'Token 商城',
  orders: '我的订单',
  wallet: '额度钱包',
  knowledge: '知识库',
  community: '工作流社区',
  notifications: '消息通知',
  admin: '管理后台'
}
const title = computed(() => {
  if (route.path.startsWith('/chat')) return 'AI 对话'
  return titles[route.path.split('/')[1]] || 'AgentHub'
})

function logout() {
  auth.logout()
  router.push('/login')
}

let timer
onMounted(() => {
  auth.fetchMe()
  timer = setInterval(() => auth.fetchMe(), 60000)
})
onUnmounted(() => clearInterval(timer))
</script>
