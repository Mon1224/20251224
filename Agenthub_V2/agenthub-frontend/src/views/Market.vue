<template>
  <div>
    <div class="card">
      <div class="row">
        <select v-model="typeId" @change="load">
          <option :value="0">全部分类</option>
          <option v-for="t in types" :key="t.id" :value="t.id">{{ t.name }}</option>
        </select>
        <input v-model="keyword" placeholder="搜索 Agent" @keyup.enter="load" style="flex:1;min-width:180px" />
        <button @click="load">搜索</button>
      </div>
    </div>

    <p v-if="error" class="error">{{ error }}</p>
    <div class="grid">
      <div v-for="a in agents" :key="a.id" class="card agent-card">
        <div class="row" style="justify-content:space-between">
          <h3>{{ a.name }}</h3>
          <span class="tag">{{ typeName(a.typeId) }}</span>
        </div>
        <div class="muted">{{ a.introduce }}</div>
        <div class="muted">安装 {{ a.sold }} · 评分 {{ (a.score / 10).toFixed(1) }}</div>
        <div class="row">
          <button class="small" @click="$router.push('/chat/' + a.id)">开始对话</button>
          <button class="small ghost" @click="install(a.id)">添加到工作台</button>
        </div>
      </div>
    </div>
    <p v-if="!agents.length" class="muted">暂无 Agent</p>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const types = ref([])
const agents = ref([])
const typeId = ref(0)
const keyword = ref('')
const error = ref('')

function typeName(id) {
  const t = types.value.find((x) => x.id === id)
  return t ? t.name : '其他'
}

async function load() {
  error.value = ''
  try {
    const params = { current: 1 }
    if (typeId.value) params.typeId = typeId.value
    if (keyword.value) params.keyword = keyword.value
    const page = await http.get('/agent/of/type', { params })
    agents.value = page.records || []
  } catch (e) {
    error.value = e.message
  }
}

async function install(id) {
  try {
    await http.put('/agent/install/' + id + '/true')
    alert('已添加到工作台')
  } catch (e) {
    alert(e.message)
  }
}

onMounted(async () => {
  try {
    types.value = await http.get('/agent-type/list')
  } catch (e) {
    error.value = e.message
  }
  await load()
})
</script>
