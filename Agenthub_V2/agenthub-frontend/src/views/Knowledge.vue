<template>
  <div>
    <div class="card">
      <h3>知识库</h3>
      <div class="row">
        <input v-model="newName" placeholder="新知识库名称" />
        <button class="small" @click="createKb">创建</button>
        <select v-model="selectedKb" @change="loadDocs">
          <option :value="null">默认库</option>
          <option v-for="kb in kbs" :key="kb.id" :value="kb.id">{{ kb.name }}</option>
        </select>
        <button class="small ghost" v-if="selectedKb" @click="deleteKb">删除当前库</button>
      </div>
      <p v-if="error" class="error">{{ error }}</p>
    </div>

    <div class="card">
      <h3>上传文档</h3>
      <div class="row">
        <input type="file" ref="fileInput" accept=".pdf,.docx,.txt,.md" />
        <button class="small" :disabled="uploading" @click="upload">上传并解析</button>
        <span v-if="msg" class="success">{{ msg }}</span>
      </div>
      <p class="muted">支持 pdf/docx/txt/md，解析完成后可用于 AI 任务引用。</p>
    </div>

    <div class="card">
      <h3>我的文档</h3>
      <table>
        <thead><tr><th>名称</th><th>类型</th><th>状态</th><th>大小</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="d in docs" :key="d.id">
            <td>{{ d.name }}</td>
            <td>{{ d.type }}</td>
            <td>
              <span class="tag" :class="d.status === 3 ? 'green' : d.status === 4 ? 'red' : 'gray'">
                {{ statusText(d.status) }}
              </span>
            </td>
            <td>{{ Math.round((d.size || 0) / 1024) }} KB</td>
            <td class="row">
              <button class="small ghost" @click="reparse(d.id)">重解析</button>
              <button class="small ghost" @click="showChunks(d.id)">Chunks</button>
              <button class="small danger" @click="remove(d.id)">删除</button>
            </td>
          </tr>
        </tbody>
      </table>
      <p v-if="!docs.length" class="muted">暂无文档</p>
      <div v-if="chunks.length" class="card" style="margin-top:12px;background:#f9fafb">
        <div class="row" style="justify-content:space-between">
          <b>Chunk 预览</b>
          <button class="small ghost" @click="chunks = []">关闭</button>
        </div>
        <div v-for="c in chunks" :key="c.chunkIndex" class="notice">
          <span class="muted">#{{ c.chunkIndex }}</span> {{ c.text }}
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import http from '../api/http'

const kbs = ref([])
const selectedKb = ref(null)
const newName = ref('')
const docs = ref([])
const chunks = ref([])
const fileInput = ref(null)
const error = ref('')
const msg = ref('')
const uploading = ref(false)

function statusText(s) {
  return { 1: '已上传', 2: '解析中', 3: '可用', 4: '失败' }[s] || s
}

async function loadKbs() {
  try {
    kbs.value = await http.get('/knowledge/base/of/me')
  } catch (e) {
    error.value = e.message
  }
}

async function loadDocs() {
  try {
    const params = {}
    if (selectedKb.value) params.knowledgeBaseId = selectedKb.value
    docs.value = await http.get('/upload/document/of/me', { params })
  } catch (e) {
    error.value = e.message
  }
}

async function createKb() {
  if (!newName.value.trim()) return
  try {
    await http.post('/knowledge/base', { name: newName.value.trim(), description: '' })
    newName.value = ''
    await loadKbs()
  } catch (e) {
    error.value = e.message
  }
}

async function deleteKb() {
  if (!selectedKb.value) return
  try {
    await http.delete('/knowledge/base/' + selectedKb.value)
    selectedKb.value = null
    await loadKbs()
    await loadDocs()
  } catch (e) {
    error.value = e.message
  }
}

async function upload() {
  const file = fileInput.value && fileInput.value.files[0]
  if (!file) {
    error.value = '请选择文件'
    return
  }
  uploading.value = true
  error.value = ''
  msg.value = ''
  try {
    const fd = new FormData()
    fd.append('file', file)
    if (selectedKb.value) fd.append('knowledgeBaseId', selectedKb.value)
    await http.post('/upload/document', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
    msg.value = '上传成功，正在后台解析'
    await loadDocs()
  } catch (e) {
    error.value = e.message
  } finally {
    uploading.value = false
  }
}

async function reparse(id) {
  try {
    await http.post('/upload/document/' + id + '/reparse')
    await loadDocs()
  } catch (e) {
    error.value = e.message
  }
}

async function showChunks(id) {
  try {
    chunks.value = await http.get('/upload/document/' + id + '/chunks')
  } catch (e) {
    error.value = e.message
  }
}

async function remove(id) {
  try {
    await http.delete('/upload/document/' + id)
    await loadDocs()
  } catch (e) {
    error.value = e.message
  }
}

onMounted(async () => {
  await loadKbs()
  await loadDocs()
})
</script>
