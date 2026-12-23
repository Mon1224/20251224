<template>
  <div>
    <p v-if="error" class="error">{{ error }}</p>
    <div class="card">
      <table>
        <thead>
          <tr><th>订单号</th><th>套餐</th><th>金额</th><th>额度</th><th>状态</th><th>操作</th></tr>
        </thead>
        <tbody>
          <tr v-for="o in orders" :key="o.id">
            <td>{{ o.id }}</td>
            <td>{{ o.packageTitle || o.packageId }}</td>
            <td>¥ {{ ((o.price || 0) / 100).toFixed(2) }}</td>
            <td>{{ o.quota }}</td>
            <td>
              <span class="tag" :class="o.status === 2 ? 'green' : o.status === 1 ? '' : 'gray'">
                {{ statusText(o.status) }}
              </span>
            </td>
            <td>
              <button v-if="o.status === 1" class="small" @click="pay(o.id)">支付</button>
              <button v-if="o.status === 1" class="small ghost" @click="cancel(o.id)">取消</button>
            </td>
          </tr>
        </tbody>
      </table>
      <p v-if="!orders.length" class="muted">暂无订单</p>
    </div>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const orders = ref([])
const error = ref('')

function statusText(s) {
  return s === 1 ? '待支付' : s === 2 ? '已支付' : '已关闭'
}

async function load() {
  try {
    const page = await http.get('/package-order/of/me', { params: { current: 1 } })
    orders.value = page.records || []
  } catch (e) {
    error.value = e.message
  }
}

async function pay(id) {
  try {
    await http.put('/package-order/pay/' + id)
    await load()
  } catch (e) {
    alert(e.message)
  }
}

async function cancel(id) {
  try {
    await http.put('/package-order/cancel/' + id)
    await load()
  } catch (e) {
    alert(e.message)
  }
}

onMounted(load)
</script>
