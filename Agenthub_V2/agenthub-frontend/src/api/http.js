import axios from 'axios'

// 统一 API 客户端：/api 由 Vite（开发）或 Nginx（生产）代理到后端
const http = axios.create({ baseURL: '/api', timeout: 60000 })

http.interceptors.request.use((config) => {
  const token = localStorage.getItem('token')
  if (token) {
    config.headers.Authorization = token
  }
  return config
})

http.interceptors.response.use(
  (resp) => {
    const body = resp.data
    if (body && body.success === false) {
      return Promise.reject(new Error(body.error || '请求失败'))
    }
    return body ? body.data : null
  },
  (err) => {
    if (err.response && err.response.status === 401) {
      localStorage.removeItem('token')
      if (location.pathname !== '/login') {
        location.href = '/login'
      }
    }
    const data = err.response && err.response.data
    const message = (data && data.error) || err.message || '网络异常'
    return Promise.reject(new Error(message))
  }
)

export default http
