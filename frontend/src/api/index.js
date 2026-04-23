// API服务文件
import axios from 'axios'

// 创建axios实例
const api = axios.create({
  baseURL: 'http://localhost:5001/api', // 后端API基础URL
  timeout: 10000, // 请求超时时间
  withCredentials: true,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 响应拦截器
api.interceptors.response.use(
  response => {
    return response.data
  },
  error => {
    // 处理错误响应
    if (error.response) {
      // 服务器返回错误状态码
      console.error('API错误:', error.response.data)
      return Promise.reject(error.response.data)
    } else if (error.request) {
      // 请求已发出，但没有收到响应
      console.error('网络错误，无法连接到服务器')
      return Promise.reject({ message: '网络错误，无法连接到服务器' })
    } else {
      // 请求配置出错
      console.error('请求错误:', error.message)
      return Promise.reject({ message: error.message })
    }
  }
)

// 登录API
export const login = (username, password) => {
  return api.post('/login', { doctor_id: username, password: password })
}


