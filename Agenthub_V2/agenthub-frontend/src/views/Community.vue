<template>
  <div>
    <div class="card">
      <h3>发布工作流</h3>
      <input v-model="form.title" placeholder="标题" style="width:100%;margin-bottom:8px" />
      <input v-model="form.images" placeholder="图片地址（可选，逗号分隔）" style="width:100%;margin-bottom:8px" />
      <textarea v-model="form.content" placeholder="分享你的工作流内容…" />
      <div class="row" style="margin-top:8px">
        <button @click="publish">发布</button>
        <span v-if="msg" class="success">{{ msg }}</span>
        <span v-if="error" class="error">{{ error }}</span>
      </div>
    </div>

    <div class="card" v-for="w in items" :key="w.id">
      <div class="row" style="justify-content:space-between">
        <h3 style="margin:0">{{ w.title }}</h3>
        <span class="muted">{{ w.authorName || w.userId }}</span>
      </div>
      <p style="white-space:pre-wrap">{{ w.content }}</p>
      <div class="muted">赞 {{ w.liked }} · 藏 {{ w.collect }} · 评论 {{ w.comments }}</div>
      <div class="row" style="margin-top:8px">
        <button class="small ghost" @click="like(w.id)">点赞</button>
        <button class="small ghost" @click="collect(w.id)">收藏</button>
        <button class="small" @click="openComments(w)">查看评论</button>
      </div>
      <div v-if="activeId === w.id" style="margin-top:12px">
        <div v-for="c in comments" :key="c.id" class="notice">
          <b>{{ c.authorName }}</b>：{{ c.content }}
          <button class="small ghost" @click="likeComment(c.id)">赞 {{ c.liked }}</button>
        </div>
        <div class="row">
          <input v-model="commentText" placeholder="写评论…" style="flex:1" />
          <button class="small" @click="addComment(w.id)">发送</button>
        </div>
      </div>
    </div>
    <p v-if="!items.length" class="muted">还没有内容，发布第一条工作流吧。</p>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'
import http from '../api/http'

const form = reactive({ title: '', images: '', content: '' })
const items = ref([])
const error = ref('')
const msg = ref('')
const activeId = ref(null)
const comments = ref([])
const commentText = ref('')

async function load() {
  try {
    items.value = await http.get('/workflow/hot')
  } catch (e) {
    error.value = e.message
  }
}

async function publish() {
  msg.value = ''
  error.value = ''
  try {
    await http.post('/workflow', { ...form })
    msg.value = '发布成功'
    form.title = ''
    form.images = ''
    form.content = ''
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function like(id) {
  try {
    await http.put('/workflow/like/' + id)
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function collect(id) {
  try {
    await http.put('/workflow/collect/' + id)
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function openComments(w) {
  activeId.value = activeId.value === w.id ? null : w.id
  if (activeId.value) {
    try {
      const page = await http.get('/workflow-comments/of/' + w.id, { params: { current: 1 } })
      comments.value = page.records || []
    } catch (e) {
      error.value = e.message
    }
  }
}

async function addComment(workflowId) {
  if (!commentText.value.trim()) return
  try {
    await http.post('/workflow-comments', { workflowId, content: commentText.value })
    commentText.value = ''
    await openComments({ id: workflowId })
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function likeComment(id) {
  try {
    await http.put('/workflow-comments/like/' + id)
    const w = items.value.find((x) => x.id === activeId.value)
    if (w) await openComments(w)
  } catch (e) {
    error.value = e.message
  }
}

onMounted(load)
</script>
