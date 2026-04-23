<template>
  <div class="report-list-container">
    <el-card class="list-card">
      <template #header>
        <div class="card-header">
          <div class="header-left">
            <span>卵巢超声影像诊断结果列表</span>
          </div>

          <div class="header-right">
            <div class="upload-zone">
              <span class="label">患者年龄:</span>
              <el-input-number
                  v-model="patientAge"
                  :min="1" :max="100"
                  size="small"
                  class="calib-input" style="width: 90px;" />

              <span class="label">标定(px/cm):</span>
              <el-input-number
                  v-model="pixelsPerCm"
                  :min="10" :max="500"
                  size="small"
                  class="calib-input" />

              <input type="file" ref="fileInput" class="hidden-input" accept="image/*,video/*" @change="handleUpload">
              <el-button type="primary" :loading="analyzing" @click="triggerUpload">
                <el-icon><Upload /></el-icon>
                {{ analyzing ? '全自动分析中...' : '上传新影像' }}
              </el-button>
            </div>
          </div>
        </div>
      </template>

      <div class="filter-section">
  <div class="custom-search-bar">
    <el-input
      v-model="searchForm.keyword"
      placeholder="搜索报告号"
      clearable
      prefix-icon="Search"
      class="bar-input"
    />

    <el-date-picker
      v-model="searchForm.dateRange"
      type="daterange"
      range-separator="至"
      start-placeholder="开始日期"
      end-placeholder="结束日期"
      value-format="YYYY-MM-DD"
      clearable
      class="bar-date"
    />

    <el-button type="primary" @click="handleSearch" class="bar-btn">
      查询
    </el-button>
  </div>
</div>

      <el-table
        :data="paginatedReports"
        style="width: 100%"
        v-loading="loading"
        border
        stripe
        highlight-current-row
      >

        <el-table-column
            label="报告号"
            width="140"
            align="center">
          <template #default="scope">
            <span
                v-if="scope.row.isPending"
                style="font-size: 13px;">
              <el-icon class="is-loading"><Loading /></el-icon> 生成中...
            </span>
            <span v-else class="report-id">rpt-{{ new Date().getFullYear() }}{{ scope.row.id.toString().padStart(4, '0') }}</span>
          </template>
        </el-table-column>
        <el-table-column label="医生工号" width="120" align="center">
          <template #default>
            <span style="color: #606266;">{{ doctorId }}</span>
          </template>
        </el-table-column>

        <el-table-column
            prop="date"
            label="检查日期"
            width="140"
            align="center" sortable>
          <template #default="scope">
            <div class="time-cell">
              {{ scope.row.date ? scope.row.date.split(' ')[0] : '--' }}
            </div>
          </template>
        </el-table-column>

        <el-table-column label="诊断报告" min-width="260" align="center">
          <template #default="scope">
            <span v-if="scope.row.isPending" style="color: #909399;">
              系统正在处理影像特征，请稍候...
            </span>

            <template v-else-if="scope.row.ai_report">
              <el-tooltip
                effect="dark"
                placement="top"
                :content="scope.row.ai_report.findings || (scope.row.ai_report.tips ? scope.row.ai_report.tips.join(' ') : '已生成AI诊断报告')"
              >
                <div class="truncate-text" style="text-align: left; color: #606266;">
                  {{ scope.row.ai_report.findings || (scope.row.ai_report.tips ? scope.row.ai_report.tips.join(' ') : '已生成AI提示，请点击查看详情') }}
                </div>
              </el-tooltip>
            </template>

            <template v-else-if="scope.row.stats?.follicle_count !== undefined">
              <el-tooltip
                effect="dark"
                placement="top"
                :content="`该切面探及卵巢结构，经系统分析，共检出卵泡 ${scope.row.stats.follicle_count} 个。建议尽早结合临床内分泌指标综合评估。`"
              >
                <div class="truncate-text" style="text-align: left; color: #606266;">
                  <el-tag size="small" type="info" effect="plain" style="margin-right: 6px;">系统默认</el-tag>
                  该切面探及卵巢结构，共检出卵泡 {{ scope.row.stats.follicle_count }} 个...
                </div>
              </el-tooltip>
            </template>

            <span v-else style="color: #909399;">
              等待分析中
            </span>
          </template>
        </el-table-column>

        <el-table-column label="检测情况" width="160" align="center">
          <template #default="scope">
            <el-tag v-if="scope.row.isPending" type="warning" effect="plain">
              <el-icon class="is-loading" style="margin-right: 4px;"><Loading /></el-icon>分析中
            </el-tag>

            <el-tag
              v-else-if="scope.row.type === 'video' && !scope.row.ai_report"
              type="primary"
              effect="light"
            >
              切面: {{ scope.row.stats?.candidate_frames?.length || 0 }}
            </el-tag>

            <el-tag
              v-else-if="scope.row.type === 'video' && scope.row.ai_report"
              :type="getFollicleTagType(scope.row.ai_report.best_measurements?.follicle?.length)"
              effect="light"
            >
              卵泡: {{ scope.row.ai_report.best_measurements?.follicle?.length || 0 }}
            </el-tag>

            <el-tag
              v-else
              :type="getFollicleTagType(scope.row.stats?.follicle_count)"
              effect="light"
            >
              卵泡: {{ scope.row.stats?.follicle_count || 0 }}
            </el-tag>
          </template>
        </el-table-column>

        <el-table-column label="操作" width="120" align="center" fixed="right">
          <template #default="scope">
            <el-button
              size="small"
              type="primary"
              :disabled="scope.row.isPending"
              @click="viewDetail(scope.row.id)"
            >
              查看详情
            </el-button>
          </template>
        </el-table-column>

        <template #empty>
          <el-empty description="暂无历史记录，请上传影像开始分析" />
        </template>
      </el-table>

      <div class="pagination-container">
        <el-pagination
          v-model:current-page="currentPage"
          v-model:page-size="pageSize"
          :page-sizes="[10, 20, 50, 100]"
          layout="total, sizes, prev, pager, next, jumper"
          :total="filteredReports.length"
          @size-change="handleSizeChange"
          @current-change="handleCurrentChange"
        />
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElNotification } from 'element-plus'
import { Tickets, Upload, Search, Loading } from '@element-plus/icons-vue'
import axios from 'axios'

const router = useRouter()
axios.defaults.withCredentials = true
const apiBaseUrl = 'http://localhost:5001'

const doctorId = ref(localStorage.getItem('doctorId') || 'doc2024001')
const allReports = ref([])
const loading = ref(false)
const analyzing = ref(false)

const fileInput = ref(null)
const pixelsPerCm = ref(80)
const patientAge = ref(28)

const searchForm = reactive({
  keyword: '',
  dateRange: null
})
const currentPage = ref(1)
const pageSize = ref(10)


const fetchHistory = async () => {
  loading.value = true
  try {
    const res = await axios.get(`${apiBaseUrl}/api/history`)
    if (res.data.success) {
      allReports.value = res.data.data
    }
  } catch (e) {
    if (e.response?.status === 401) {
      console.error("鉴权失败，Session Cookie已失效或未传递");
      ElMessage.error('登录状态失效，请重新登录')
      localStorage.removeItem('user')
      router.push('/')
    } else {
      ElMessage.error('获取记录失败')
    }
  } finally {
    loading.value = false
  }
}

const getFollicleTagType = (count) => {
  if (!count || count === 0) return 'info'
  if (count > 10) return 'danger'
  return 'success'
}

const filteredReports = computed(() => {
  let result = allReports.value

  if (searchForm.keyword) {
    const kw = searchForm.keyword.toLowerCase()
    result = result.filter(r =>
      (r.id && r.id.toString().includes(kw))
    )
  }

  if (searchForm.dateRange && searchForm.dateRange.length === 2) {
    const startDate = new Date(searchForm.dateRange[0]).getTime()
    const endDate = new Date(searchForm.dateRange[1]).getTime() + 86400000

    result = result.filter(r => {
      if (!r.date) return false
      const reportDate = new Date(r.date).getTime()
      return reportDate >= startDate && reportDate < endDate
    })
  }

  return result
})

const paginatedReports = computed(() => {
  const start = (currentPage.value - 1) * pageSize.value
  const end = start + pageSize.value
  return filteredReports.value.slice(start, end)
})

const handleSearch = () => {
  currentPage.value = 1
}

const handleSizeChange = (val) => {
  pageSize.value = val
  currentPage.value = 1
}

const handleCurrentChange = (val) => {
  currentPage.value = val
}

const viewDetail = (id) => {
  router.push(`/report/detail/${id}`)
}

const triggerUpload = () => {
  fileInput.value.click()
}

const handleUpload = async (e) => {
  const file = e.target.files[0]
  if (!file) return

  analyzing.value = true

  const tempId = 'temp_' + Date.now()
  const now = new Date()
  const dateStr = `${now.getFullYear()}-${String(now.getMonth()+1).padStart(2,'0')}-${String(now.getDate()).padStart(2,'0')} ${String(now.getHours()).padStart(2,'0')}:${String(now.getMinutes()).padStart(2,'0')}`

  const pendingRecord = {
    id: tempId,
    filename: file.name,
    date: dateStr,
    isPending: true,
    stats: {}
  }

  allReports.value.unshift(pendingRecord)
  currentPage.value = 1

  const formData = new FormData()
  formData.append('file', file)
  formData.append('doctor_id', doctorId.value)
  formData.append('pixels_per_cm', pixelsPerCm.value)
  formData.append('age', patientAge.value)

  try {
    let res
    if (file.type.startsWith('image/')) {
      res = await axios.post(`${apiBaseUrl}/api/segment`, formData)
    } else {
      const resConv = await axios.post(`${apiBaseUrl}/api/video/convert`, formData)
      if (resConv.data.success) {
        res = await axios.post(`${apiBaseUrl}/api/video/analyze`, {
          server_filename: resConv.data.data.server_filename,
          pixels_per_cm: pixelsPerCm.value
        })
      }
    }

    if (res?.data?.success) {
      await fetchHistory()
      const newRecord = allReports.value[0]
      const currentYear = new Date().getFullYear()
      const displayId = newRecord?.id ? `rpt-${currentYear}${newRecord.id.toString().padStart(4, '0')}` : '新影像'

      ElNotification({
        title: '分析完成',
        message: `报告单号【 ${displayId} 】已成功生成并入库`,
        type: 'success',
        duration: 4500
      })

      currentPage.value = 1
    } else {
      throw new Error(res?.data?.error || '处理失败')
    }
  } catch (e) {
    allReports.value = allReports.value.filter(item => item.id !== tempId)
    ElMessage.error('上传分析失败: ' + (e.message || '未知错误'))
  } finally {
    analyzing.value = false
    fileInput.value.value = ''
  }
}

onMounted(() => {
  fetchHistory()
})
</script>

<style scoped>
.report-list-container {
  padding: 20px;
  background-color: #ffffff;
  min-height: calc(100vh - 60px);
}

.truncate-text {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  width: 100%;
}

.list-card {
  border-radius: 8px;
  box-shadow: none;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.header-left {
  display: flex;
  align-items: center;
  font-size: 18px;
  font-weight: 600;
  color: #303133;
}



.header-right {
  display: flex;
  align-items: center;
  gap: 15px;
}


.upload-zone {
  display: flex;
  align-items: center;
  background: #f8f9fa;
  padding: 6px 12px;
  border-radius: 6px;
  border: 1px solid #dcdfe6;
}

.upload-zone .label {
  font-size: 13px;
  margin-right: 8px;
  color: #606266;
}

.calib-input {
  width: 110px;
  margin-right: 15px;
}

.hidden-input {
  display: none;
}

.filter-section {
  margin-bottom: 20px;
}
.custom-search-bar {
  display: flex;
  align-items: center;
  gap: 16px;
  width: 100%;
}
.bar-input {
  width: 240px;
  flex-shrink: 0;
}
.bar-date {
  flex: 1;
}

:deep(.el-date-editor.bar-date) {
  width: 100%;
}

.bar-btn {
  width: 80px;
  flex-shrink: 0;
}
.search-form .el-form-item {
  margin-bottom: 0;
  margin-right: 0;
}

.report-id {
  color: #303133;
  font-weight: 400;
}

.time-cell {
  display: flex;
  align-items: center;
  justify-content: center;
  color: #606266;
}

.report-summary {
  color: #606266;
  line-height: 1.5;
}

.pagination-container {
  margin-top: 20px;
  display: flex;
  justify-content: flex-end;
}

:deep(.el-table th.el-table__cell) {
  background-color: #f5f7fa;
  color: #606266;
}
</style>