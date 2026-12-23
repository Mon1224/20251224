<template>
  <div>
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h3 style="margin:0">消息通知</h3>
        <button class="small ghost" @click="readAll">全部已读</button>
      </div>
      <p v-if="error" class="error">{{ error }}</p>
      <div v-for="n in items" :key="n.id" class="notice">
        <div class="row" style="justify-content:space-between">
          <b>{{ n.title }}</b>
          <span class="muted">{{ n.createTime }}</span>
        </div>
        <div>{{ n.content }}</div>
        <button v-if="n.isRead === 0" class="small ghost" style="margin-top:6px" @click="read(n.id)">标记已读</button>
      </div>
      <p v-if="!items.length" class="muted">暂无通知</p>
    </div>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const items = ref([])
const error = ref('')

async function load() {
  try {
    const page = await http.get('/notification/of/me', { params: { current: 1 } })
    items.value = page.records || []
  } catch (e) {
    error.value = e.message
  }
}

async function read(id) {
  try {
    await http.put('/notification/read/' + id)
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function readAll() {
  try {
    await http.put('/notification/read-all')
    await load()
  } catch (e) {
    error.value = e.message
  }
}

onMounted(load)
</script>
