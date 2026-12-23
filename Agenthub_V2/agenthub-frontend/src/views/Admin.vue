<template>
  <div>
    <div class="row" style="margin-bottom:14px">
      <button v-for="t in tabs" :key="t.key" class="small"
              :class="tab === t.key ? '' : 'ghost'" @click="switchTab(t.key)">{{ t.label }}</button>
    </div>
    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="msg" class="success">{{ msg }}</p>

    <div v-if="tab === 'dashboard'" class="grid">
      <div class="card"><h3>用户数</h3><div style="font-size:28px">{{ dashboard.users ?? '-' }}</div></div>
      <div class="card"><h3>上架 Agent</h3><div style="font-size:28px">{{ dashboard.agents ?? '-' }}</div></div>
      <div class="card"><h3>AI 任务</h3><div style="font-size:28px">{{ dashboard.tasks ?? '-' }}</div></div>
      <div class="card"><h3>工作流</h3><div style="font-size:28px">{{ dashboard.workflows ?? '-' }}</div></div>
      <div class="card">
        <h3>销售</h3>
        <div>GMV ¥ {{ dashboard.sales?.gmvYuan ?? 0 }}</div>
        <div class="muted">已支付 {{ dashboard.sales?.paidOrders ?? 0 }} 单 / 售出 {{ dashboard.sales?.soldQuota ?? 0 }} 额度</div>
      </div>
      <div class="card">
        <h3>平台成本</h3>
        <div>累计 {{ dashboard.platform?.costTotal ?? 0 }}</div>
        <div class="muted">本月 {{ dashboard.platform?.costThisMonth ?? 0 }} / 预算 {{ dashboard.platform?.monthlyBudget ?? 0 }}</div>
        <div class="muted">预算使用 {{ dashboard.platform?.budgetUsagePercent ?? 0 }}%</div>
      </div>
      <div class="card">
        <h3>消息通道</h3>
        <div>{{ dashboard.channel }}（MQ {{ dashboard.mqEnabled ? '已启用' : '未启用' }}）</div>
        <button class="small ghost" style="margin-top:8px" @click="loadDashboard">刷新</button>
      </div>
    </div>

    <div v-if="tab === 'agents'" class="card">
      <div class="row" style="margin-bottom:10px">
        <input v-model="agentForm.name" placeholder="名称" />
        <input v-model.number="agentForm.typeId" placeholder="分类 id" style="width:100px" />
        <input v-model="agentForm.model" placeholder="模型" style="width:170px" />
        <input v-model="agentForm.introduce" placeholder="简介" style="flex:1" />
        <button class="small" @click="createAgent">新增</button>
      </div>
      <table>
        <thead><tr><th>id</th><th>名称</th><th>模型</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="a in agents" :key="a.id">
            <td>{{ a.id }}</td><td>{{ a.name }}</td><td>{{ a.model }}</td>
            <td><span class="tag" :class="a.status === 1 ? 'green' : 'gray'">{{ a.status === 1 ? '上架' : '下架' }}</span></td>
            <td>
              <button class="small ghost" @click="toggleAgent(a)">{{ a.status === 1 ? '下架' : '上架' }}</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="tab === 'packages'" class="card">
      <div class="row" style="margin-bottom:10px">
        <input v-model="pkgForm.title" placeholder="套餐标题" />
        <input v-model.number="pkgForm.payValue" placeholder="售价(分)" style="width:110px" />
        <input v-model.number="pkgForm.actualValue" placeholder="额度" style="width:110px" />
        <button class="small" @click="createPackage">新增套餐</button>
      </div>
      <div class="row" style="margin-bottom:10px">
        <input v-model="seckillForm.title" placeholder="秒杀标题" />
        <input v-model.number="seckillForm.payValue" placeholder="售价(分)" style="width:100px" />
        <input v-model.number="seckillForm.actualValue" placeholder="额度" style="width:100px" />
        <input v-model.number="seckillForm.stock" placeholder="库存" style="width:80px" />
        <button class="small" @click="createSeckill">新增秒杀</button>
      </div>
      <table>
        <thead><tr><th>id</th><th>标题</th><th>类型</th><th>价格</th><th>额度</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="p in packages" :key="p.id">
            <td>{{ p.id }}</td><td>{{ p.title }}</td>
            <td>{{ p.type === 1 ? '秒杀' : '套餐' }}</td>
            <td>¥ {{ ((p.payValue || 0) / 100).toFixed(2) }}</td>
            <td>{{ p.actualValue }}</td>
            <td>{{ p.status === 1 ? '在售' : '下架' }}</td>
            <td><button class="small ghost" @click="togglePackage(p)">{{ p.status === 1 ? '下架' : '上架' }}</button></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="tab === 'users'" class="card">
      <div class="row" style="margin-bottom:10px">
        <input v-model="userKeyword" placeholder="手机号搜索" />
        <button class="small" @click="loadUsers">搜索</button>
      </div>
      <table>
        <thead><tr><th>id</th><th>手机号</th><th>昵称</th><th>角色</th><th>额度</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          <tr v-for="u in users" :key="u.id">
            <td>{{ u.id }}</td><td>{{ u.phone }}</td><td>{{ u.nickName }}</td>
            <td>{{ u.role }}</td><td>{{ u.credits }}</td>
            <td>{{ u.status === 1 ? '正常' : '禁用' }}</td>
            <td class="row">
              <button class="small ghost" @click="adjust(u)">调整额度</button>
              <button class="small ghost" @click="toggleUser(u)">{{ u.status === 1 ? '禁用' : '启用' }}</button>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="tab === 'orders'" class="card">
      <table>
        <thead><tr><th>订单号</th><th>用户</th><th>套餐</th><th>金额</th><th>额度</th><th>状态</th></tr></thead>
        <tbody>
          <tr v-for="o in orders" :key="o.id">
            <td>{{ o.id }}</td><td>{{ o.userId }}</td><td>{{ o.packageTitle }}</td>
            <td>¥ {{ ((o.price || 0) / 100).toFixed(2) }}</td><td>{{ o.quota }}</td>
            <td>{{ { 1: '待支付', 2: '已支付', 3: '已关闭' }[o.status] || o.status }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="tab === 'ops'" class="card">
      <div class="row" style="margin-bottom:12px">
        <button class="small" @click="closeExpired">关闭超时订单</button>
        <button class="small" @click="reconcile">秒杀库存对账</button>
        <button class="small ghost" @click="loadChannel">查看消息通道</button>
      </div>
      <pre v-if="pricing" style="background:#f9fafb;padding:12px;border-radius:8px">{{ pricing }}</pre>
    </div>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'
import http from '../api/http'

const tabs = [
  { key: 'dashboard', label: '运营看板' },
  { key: 'agents', label: 'Agent 管理' },
  { key: 'packages', label: '套餐管理' },
  { key: 'users', label: '用户管理' },
  { key: 'orders', label: '订单' },
  { key: 'ops', label: '运维' }
]
const tab = ref('dashboard')
const error = ref('')
const msg = ref('')
const dashboard = ref({})
const agents = ref([])
const packages = ref([])
const users = ref([])
const orders = ref([])
const pricing = ref('')
const userKeyword = ref('')

const agentForm = reactive({ name: '', typeId: 1, model: 'deepseek-v4.1-flash', introduce: '管理端创建' })
const pkgForm = reactive({ title: '', payValue: 1000, actualValue: 50000 })
const seckillForm = reactive({ title: '', payValue: 100, actualValue: 1000, stock: 10 })

async function loadDashboard() {
  try { dashboard.value = await http.get('/admin/dashboard') } catch (e) { error.value = e.message }
}
async function loadAgents() {
  try { agents.value = (await http.get('/admin/agents')).records || [] } catch (e) { error.value = e.message }
}
async function loadPackages() {
  try { packages.value = (await http.get('/admin/packages')).records || [] } catch (e) { error.value = e.message }
}
async function loadUsers() {
  try { users.value = (await http.get('/admin/users', { params: { current: 1, keyword: userKeyword.value } })).records || [] } catch (e) { error.value = e.message }
}
async function loadOrders() {
  try { orders.value = (await http.get('/admin/orders', { params: { current: 1 } })).records || [] } catch (e) { error.value = e.message }
}

async function switchTab(key) {
  tab.value = key
  error.value = ''
  if (key === 'dashboard') await loadDashboard()
  if (key === 'agents') await loadAgents()
  if (key === 'packages') await loadPackages()
  if (key === 'users') await loadUsers()
  if (key === 'orders') await loadOrders()
  if (key === 'ops') await loadChannel()
}

async function createAgent() {
  try { await http.post('/admin/agent', { ...agentForm }); msg.value = 'Agent 已创建'; await loadAgents() } catch (e) { error.value = e.message }
}
async function toggleAgent(a) {
  try { await http.put('/admin/agent/' + a.id + '/status/' + (a.status === 1 ? 0 : 1)); await loadAgents() } catch (e) { error.value = e.message }
}
async function createPackage() {
  try { await http.post('/admin/package', { ...pkgForm }); msg.value = '套餐已创建'; await loadPackages() } catch (e) { error.value = e.message }
}
async function createSeckill() {
  const now = Date.now()
  const pad = (n) => String(n).padStart(2, '0')
  const fmt = (t) => {
    const d = new Date(t)
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
  }
  const body = { ...seckillForm, userLimit: 1, beginTime: fmt(now - 3600000), endTime: fmt(now + 3600000) }
  try { await http.post('/admin/package/seckill', body); msg.value = '秒杀套餐已创建'; await loadPackages() } catch (e) { error.value = e.message }
}
async function togglePackage(p) {
  try { await http.put('/admin/package/' + p.id + '/status/' + (p.status === 1 ? 2 : 1)); await loadPackages() } catch (e) { error.value = e.message }
}
async function adjust(u) {
  const delta = Number(prompt('调整额度（正数增加 / 负数扣减）', '1000'))
  if (!delta) return
  try {
    await http.put('/admin/user/' + u.id + '/quota', { delta, reason: '管理员调整' })
    msg.value = '额度已调整'
    await loadUsers()
  } catch (e) { error.value = e.message }
}
async function toggleUser(u) {
  try { await http.put('/admin/user/' + u.id + '/status/' + (u.status === 1 ? 0 : 1)); await loadUsers() } catch (e) { error.value = e.message }
}
async function closeExpired() {
  try { msg.value = JSON.stringify(await http.post('/admin/ops/close-expired')) } catch (e) { error.value = e.message }
}
async function reconcile() {
  try { msg.value = JSON.stringify(await http.post('/admin/ops/reconcile-stock')) } catch (e) { error.value = e.message }
}
async function loadChannel() {
  try {
    const channel = await http.get('/admin/ops/channel')
    const price = await http.get('/admin/pricing')
    pricing.value = JSON.stringify({ channel, pricing: price }, null, 2)
  } catch (e) { error.value = e.message }
}

onMounted(loadDashboard)
</script>
