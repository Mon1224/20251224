<template>
  <div>
    <p v-if="error" class="error">{{ error }}</p>
    <div class="grid">
      <div v-for="p in packages" :key="p.id" class="card agent-card">
        <div class="row" style="justify-content:space-between">
          <h3>{{ p.title }}</h3>
          <span class="tag" :class="p.type === 1 ? 'red' : ''">{{ p.type === 1 ? '秒杀' : '套餐' }}</span>
        </div>
        <div class="muted">{{ p.subTitle }}</div>
        <div>¥ {{ (p.payValue / 100).toFixed(2) }} → {{ p.actualValue }} 额度</div>
        <div v-if="p.type === 1" class="muted">
          库存 {{ p.stock }} · {{ p.beginTime }} ~ {{ p.endTime }}
        </div>
        <div class="row">
          <button class="small" :disabled="busy" @click="buy(p)">
            {{ p.type === 1 ? '立即抢购' : '立即购买' }}
          </button>
        </div>
      </div>
    </div>
    <p v-if="!packages.length" class="muted">暂无可购买套餐</p>
    <p v-if="msg" class="success">{{ msg }}</p>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const packages = ref([])
const error = ref('')
const msg = ref('')
const busy = ref(false)

async function load() {
  try {
    packages.value = await http.get('/package/list')
  } catch (e) {
    error.value = e.message
  }
}

async function buy(p) {
  busy.value = true
  error.value = ''
  msg.value = ''
  try {
    const orderId = p.type === 1
      ? await http.post('/package-order/seckill/' + p.id)
      : await http.post('/package-order/' + p.id)
    await http.put('/package-order/pay/' + orderId)
    msg.value = '购买成功，额度已到账（订单 ' + orderId + '）'
    await load()
  } catch (e) {
    error.value = e.message
  } finally {
    busy.value = false
  }
}

onMounted(load)
</script>
