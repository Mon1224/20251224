<template>
  <div>
    <p v-if="error" class="error">{{ error }}</p>
    <div class="grid">
      <div v-for="a in agents" :key="a.id" class="card agent-card">
        <h3>{{ a.name }}</h3>
        <div class="muted">{{ a.introduce }}</div>
        <div class="row">
          <button class="small" @click="$router.push('/chat/' + a.id)">继续对话</button>
          <button class="small ghost" @click="remove(a.id)">移除</button>
        </div>
      </div>
    </div>
    <p v-if="!agents.length" class="muted">还没有添加 Agent，去市场逛逛吧。</p>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const agents = ref([])
const error = ref('')

async function load() {
  try {
    agents.value = await http.get('/agent/of/me')
  } catch (e) {
    error.value = e.message
  }
}

async function remove(id) {
  try {
    await http.put('/agent/install/' + id + '/false')
    await load()
  } catch (e) {
    alert(e.message)
  }
}

onMounted(load)
</script>
