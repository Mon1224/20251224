import { createRouter, createWebHistory } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const routes = [
  { path: '/login', component: () => import('../views/Login.vue'), meta: { public: true } },
  {
    path: '/',
    component: () => import('../views/Layout.vue'),
    children: [
      { path: '', redirect: '/market' },
      { path: 'market', component: () => import('../views/Market.vue') },
      { path: 'workbench', component: () => import('../views/Workbench.vue') },
      { path: 'chat/:agentId', component: () => import('../views/Chat.vue') },
      { path: 'store', component: () => import('../views/Store.vue') },
      { path: 'orders', component: () => import('../views/Orders.vue') },
      { path: 'wallet', component: () => import('../views/Wallet.vue') },
      { path: 'community', component: () => import('../views/Community.vue') },
      { path: 'notifications', component: () => import('../views/Notifications.vue') },
      { path: 'knowledge', component: () => import('../views/Knowledge.vue') },
      { path: 'admin', component: () => import('../views/Admin.vue'), meta: { admin: true } }
    ]
  }
]

const router = createRouter({ history: createWebHistory(), routes })

router.beforeEach(async (to) => {
  const auth = useAuthStore()
  if (to.meta.public) return true
  if (!auth.token) return '/login'
  if (!auth.user) {
    await auth.fetchMe()
    if (!auth.user) return '/login'
  }
  if (to.meta.admin && !auth.isAdmin) return '/market'
  return true
})

export default router
