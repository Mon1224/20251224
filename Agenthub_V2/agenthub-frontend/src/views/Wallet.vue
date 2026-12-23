<template>
  <div>
    <p v-if="error" class="error">{{ error }}</p>
    <div class="grid">
      <div class="card">
        <h3>额度钱包</h3>
        <div style="font-size:32px;font-weight:700">{{ wallet.credits ?? 0 }}</div>
        <div class="muted">可用额度（冻结 {{ wallet.frozenQuota ?? 0 }}）</div>
        <button class="small ghost" style="margin-top:10px" @click="sign">每日签到 +500</button>
      </div>
      <div class="card">
        <h3>近 7 天 AI 用量</h3>
        <div>任务 {{ stats.totalTasks ?? 0 }} 个</div>
        <div class="muted">输入 {{ stats.totalInputTokens ?? 0 }} / 输出 {{ stats.totalOutputTokens ?? 0 }} Tokens</div>
        <div class="muted">消耗额度 {{ stats.totalCredits ?? 0 }}</div>
      </div>
    </div>

    <div class="card">
      <h3>额度流水</h3>
      <table>
        <thead><tr><th>时间</th><th>类型</th><th>变动</th><th>说明</th></tr></thead>
        <tbody>
          <tr v-for="l in logs" :key="l.id">
            <td>{{ l.createTime }}</td>
            <td>{{ typeText(l.type) }}</td>
            <td :style="{ color: l.delta >= 0 ? '#15803d' : '#b91c1c' }">{{ l.delta > 0 ? '+' : '' }}{{ l.delta }}</td>
            <td>{{ l.info }}</td>
          </tr>
        </tbody>
      </table>
      <p v-if="!logs.length" class="muted">暂无流水</p>
    </div>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const wallet = ref({})
const stats = ref({})
const logs = ref([])
const error = ref('')

function typeText(t) {
  return { 1: '签到', 2: '充值', 3: '任务冻结', 4: '任务结算', 5: '管理员调整' }[t] || t
}

async function load() {
  try {
    wallet.value = await http.get('/user/wallet')
    stats.value = await http.get('/ai/usage/stats', { params: { days: 7 } })
    const page = await http.get('/user/wallet/log', { params: { current: 1 } })
    logs.value = page.records || []
  } catch (e) {
    error.value = e.message
  }
}

async function sign() {
  try {
    await http.post('/user/sign')
    await load()
  } catch (e) {
    alert(e.message)
  }
}

onMounted(load)
</script>
