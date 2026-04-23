// src/router/index.js
import { createRouter, createWebHistory } from 'vue-router'
import Login from '../pages/Login.vue'
import Main from '../pages/Main.vue'
import ReportList from '../pages/ReportList.vue'

const routes = [
  { path: '/', component: Login },
  { path: '/ReportList', component: ReportList },
  { path: '/report/detail/:id', component: Main },
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

export default router
