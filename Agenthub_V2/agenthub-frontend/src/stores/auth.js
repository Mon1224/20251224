import { defineStore } from 'pinia'
import http from '../api/http'

export const useAuthStore = defineStore('auth', {
  state: () => ({
    token: localStorage.getItem('token') || '',
    user: null
  }),
  getters: {
    isAdmin: (state) => state.user && state.user.role === 'ADMIN'
  },
  actions: {
    async login(phone, code) {
      const token = await http.post('/user/login', { phone, code })
      this.token = token
      localStorage.setItem('token', token)
      await this.fetchMe()
    },
    async fetchMe() {
      if (!this.token) return
      try {
        this.user = await http.get('/user/me')
      } catch (e) {
        this.logout()
      }
    },
    logout() {
      this.token = ''
      this.user = null
      localStorage.removeItem('token')
    }
  }
})
