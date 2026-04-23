<template>
  <div class="container" :style="{ backgroundImage: `url(/static/background.jpg)` }">

    <div class="login-card-wrapper">
      <div class="card">
        <div class="card-body">
          <img src="/static/logo.jpg" alt="Logo" class="logo" v-if="isLoginMode" />

          <h2 class="card-title">{{ isLoginMode ? '卵巢超声影像分析系统' : '医生账号注册' }}</h2>

          <el-form
            ref="loginFormRef"
            :model="loginForm"
            :rules="rules"
            class="login-form"
            @submit.prevent="isLoginMode ? handleSubmit() : handleRegister()"
          >
            <el-form-item prop="username">
              <el-input
                v-model="loginForm.username"
                :placeholder="isLoginMode ? '用户名 (医生工号)' : '设置用户名 (医生工号)'"
                :prefix-icon="User"
              />
            </el-form-item>

            <el-form-item prop="password">
              <el-input
                v-model="loginForm.password"
                type="password"
                :placeholder="isLoginMode ? '密码' : '设置密码'"
                :prefix-icon="Lock"
                show-password
              />
            </el-form-item>

            <el-form-item prop="confirmPassword" v-if="!isLoginMode">
              <el-input
                v-model="loginForm.confirmPassword"
                type="password"
                placeholder="请再次输入确认密码"
                :prefix-icon="Lock"
                show-password
              />
            </el-form-item>

            <el-form-item v-if="isLoginMode">
              <el-checkbox v-model="loginForm.remember">记住我</el-checkbox>
            </el-form-item>

            <el-form-item>
              <el-button
                type="primary"
                class="login-form-button"
                @click="isLoginMode ? handleSubmit() : handleRegister()"
                :loading="loading"
              >
                {{ isLoginMode ? '登 录' : '立 即 注 册' }}
              </el-button>

              <div class="action-links">
                <a href="#" class="toggle-link" @click.prevent="toggleMode">
                  {{ isLoginMode ? '没有账号？立即注册 &rarr;' : '&larr; 已有账号？返回登录' }}
                </a>
              </div>
            </el-form-item>

          </el-form>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive } from 'vue'
import { useRouter } from 'vue-router'
import { User, Lock } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'
import { login } from '@/api'
import axios from 'axios'
const router = useRouter()
const loginFormRef = ref(null)
const loading = ref(false)

const isLoginMode = ref(true)

const loginForm = reactive({
  username: '',
  password: '',
  confirmPassword: '',
  remember: true
})

const rules = {
  username: [{ required: true, message: '请输入用户名', trigger: 'blur' }],
  password: [{ required: true, message: '请输入密码', trigger: 'blur' }]
}

// 切换模式并重置表单
const toggleMode = () => {
  isLoginMode.value = !isLoginMode.value
  if (loginFormRef.value) {
    loginFormRef.value.resetFields()
  }
  loginForm.confirmPassword = ''
}

// 登录
const handleSubmit = async () => {
  if (!loginFormRef.value) return
  try {
    await loginFormRef.value.validate()
    loading.value = true

    const response = await login(loginForm.username, loginForm.password)

    if (response.success) {
      localStorage.setItem('user', JSON.stringify(response.user))
      localStorage.setItem('doctorId', response.user.doctor_id)

      if (loginForm.remember) {
        localStorage.setItem('remember', 'true')
      }
      ElMessage.success('登录成功')
      router.push('/ReportList')
    } else {
      ElMessage.error(response.error || '登录失败')
    }
  } catch (error) {
    console.error('登录失败:', error)
    ElMessage.error(error.message || '账号或密码验证错误')
  } finally {
    loading.value = false
  }
}

//注册逻辑
const handleRegister = async () => {
  if (!loginFormRef.value) return
  try {
    await loginFormRef.value.validate()

    if (loginForm.password !== loginForm.confirmPassword) {
      ElMessage.error('两次输入的密码不一致！')
      return
    }

    loading.value = true

    const res = await axios.post('http://localhost:5001/api/register', {
      doctor_id: loginForm.username,
      password: loginForm.password
    })

    if (res.data.success) {
      ElMessage.success('注册成功！请使用新账号登录。')
      toggleMode()
    } else {
      ElMessage.error(res.data.error || '注册失败')
    }
  } catch (error) {
    ElMessage.error(error.response?.data?.error || '注册请求失败，请检查网络')
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.container {
  width: 100vw;
  min-height: 100vh;
  display: flex;
  align-items: center;

  justify-content: flex-start;
  padding-left: 8%;

  box-sizing: border-box;
  background-size: cover;
  background-position: center;
  background-repeat: no-repeat;
  position: relative;
  z-index: 1;
}

.login-card-wrapper {
  width: 100%;
  max-width: 420px;
}

.card {
  background: #ffffff;
  border-radius: 12px;
  box-shadow: 0 8px 30px rgba(0, 0, 0, 0.15);
  padding: 35px 30px;
  border: none;
}

.card-body {
  display: flex;
  flex-direction: column;
  align-items: center;
}

.logo {
  width: auto;
  height: 150px;
  margin-bottom: 10px;
}

.card-title {
  font-size: 22px;
  font-weight: bold;
  margin-bottom: 30px;
  color: #303133;
  text-align: center;
  letter-spacing: 1px;
}

.login-form {
  width: 100%;
}

.login-form :deep(.el-input__wrapper) {
  height: 44px;
  font-size: 14px;
}

.login-form-button {
  width: 100%;
  height: 44px;
  border-radius: 6px;
  font-size: 16px;
  font-weight: bold;
  letter-spacing: 2px;
  margin-top: 10px;
}

.action-links {
  width: 100%;
  display: flex;
  justify-content: center;
  margin-top: 15px;
}

.toggle-link {
  color: #606266;
  text-decoration: none;
  font-size: 14px;
  transition: color 0.3s ease;
}

.toggle-link:hover {
  color: #409eff;
}

@media (max-width: 768px) {
  .container {
    padding-left: 0;
    justify-content: center;
  }
  .login-card-wrapper {
    padding: 0 20px;
  }
}
</style>