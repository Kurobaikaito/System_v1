<template>
  <div class="workstation-container">
    <div class="sys-header no-print">
      <div class="header-left">
        <span class="info-item">医生工号: {{ doctorId }}</span>
      </div>

      <div class="header-center">
        <span class="info-item">报告单号: rpt2026{{ recordId?.toString().padStart(4, '0') }}</span>
      </div>

      <div class="header-right">
        <span class="report-date">报告日期: {{ formattedDate }}</span>
        <el-button class="custom-btn" size="small" @click="goBack">
          <el-icon><ArrowLeft /></el-icon> 返回列表
        </el-button>
      </div>
    </div>

    <div class="workspace-body" v-loading="loading">
     <el-row :gutter="20" class="full-height-row" v-if="record">

        <!-- 左侧列 -->
        <el-col :span="8" class="layout-col">
          <el-card shadow="never" class="panel-card upper-card">
            <template #header><div class="panel-title">原始影像</div></template>
            <div class="dicom-viewer">
              <video
                v-if="record.type === 'video'"
                :src="getPreviewVideoUrl(record.filename)"
                controls
                class="viewer-img"
              ></video>
              <el-image
                v-else
                :src="getMediaUrl(record.filename)"
                :preview-src-list="[getMediaUrl(record.filename)]"
                preview-teleported
                fit="contain"
                class="viewer-img"
              />
            </div>
          </el-card>

          <el-card shadow="never" class="panel-card lower-card">
            <template #header>
              <div class="panel-title">
                卵泡测量表
              </div>
            </template>
            <el-table :data="follicleTableData" size="small" stripe height="100%" class="custom-table">
              <el-table-column prop="id" label="编号" width="60" align="center" />
              <el-table-column prop="major_axis_mm" label="长径(mm)" align="center" />
              <el-table-column prop="minor_axis_mm" label="短径(mm)" align="center" />
              <el-table-column prop="area" label="面积(cm²)" align="center" />
            </el-table>
          </el-card>
        </el-col>

        <!-- 中间列 -->
        <el-col :span="8" class="layout-col">
          <el-card shadow="never" class="panel-card upper-card">
            <template #header><div class="panel-title">全局分析结果</div></template>
            <div class="dicom-viewer">
              <video
                v-if="record.type === 'video' && record.overlay_url"
                :src="getFullUrl(record.overlay_url)"
                controls autoplay loop
                class="viewer-img"
              ></video>
              <el-image
                v-else-if="record.overlay_url"
                :src="getFullUrl(record.overlay_url)"
                :preview-src-list="[getFullUrl(record.overlay_url)]"
                preview-teleported
                fit="contain"
                class="viewer-img"
              />
              <el-image
                v-else-if="record.mask_image"
                :src="'data:image/jpeg;base64,' + record.mask_image"
                :preview-src-list="['data:image/jpeg;base64,' + record.mask_image]"
                preview-teleported
                fit="contain"
                class="viewer-img"
              />
              <el-empty v-else description="未找到分析影像" :image-size="60" />
            </div>
          </el-card>

          <!-- 动态切换图表与代表剖面图 -->
          <el-card shadow="never" class="panel-card lower-card">
            <template #header>
              <div class="panel-title">{{ record.type === 'video' ? '代表剖面图' : '卵泡直径分布统计' }}</div>
            </template>

            <div class="stats-split-container">
              <!-- 图片模式：展示 Echarts 柱状图 -->
              <div v-if="record.type !== 'video'" ref="chartRef" class="echarts-container"></div>

              <!-- 视频模式：精准展示后端评选出的最优分割测量图 -->
              <template v-else>
                <div v-if="isReportGenerated" class="rep-frame-box-full">
                  <el-image
                    v-if="record.ai_report?.best_overlay_filename"
                    :src="getOutputMediaUrl(record.ai_report.best_overlay_filename)"
                    fit="contain"
                    class="full-rep-img"
                    :preview-src-list="[getOutputMediaUrl(record.ai_report.best_overlay_filename)]"
                    preview-teleported
                  ></el-image>
                  <el-image
                    v-else-if="representativeFrame"
                    :src="getOutputMediaUrl(representativeFrame)"
                    fit="contain"
                    class="full-rep-img"
                    :preview-src-list="[getOutputMediaUrl(representativeFrame)]"
                    preview-teleported
                  ></el-image>
                </div>
                <div v-else class="waiting-analysis-container">
                  Waiting for analyzing...
                </div>
              </template>
            </div>
          </el-card>
        </el-col>

        <!-- 右侧列 -->
        <el-col :span="8" class="layout-col">
          <el-card shadow="never" class="panel-card full-card">
            <template #header>
              <div class="panel-title relative-title">
                {{ (record.type === 'video' && !isReportGenerated) ? '筛选关键帧' : '诊断报告' }}
                <!-- 悬浮标识 -->
                <div v-if="record.type === 'video' && isReportGenerated && galleryFrames.length > 0" class="header-action-right">
                  <el-popover
                    placement="left-start"
                    title="关键特征切面库"
                    :width="280"
                    trigger="hover"
                  >
                    <template #reference>
                      <el-button type="success" plain size="small" circle class="film-popover-btn">
                        <el-icon><Film /></el-icon>
                      </el-button>
                    </template>

                    <!-- 气泡内的关键帧画廊 -->
                    <div class="popover-gallery-scroll">
                      <div v-for="frame in galleryFrames" :key="frame" class="popover-gallery-item">
                        <el-image
                          :src="getOutputMediaUrl(frame)"
                          fit="contain"
                          class="popover-img"
                          :preview-src-list="[getOutputMediaUrl(frame)]"
                          preview-teleported
                        />
                      </div>
                    </div>
                  </el-popover>
                </div>
              </div>
            </template>

            <div class="report-content">
              <!-- 状态一：视频模式且未生成报告 -> 全屏展示竖向画廊供医生挑选 -->
              <div v-if="record.type === 'video' && !isReportGenerated" class="full-gallery-container">
                <div class="gallery-scroll-area">
                  <div v-for="(frame, index) in galleryFrames" :key="frame" class="gallery-item">
                    <el-image
                      :src="getOutputMediaUrl(frame)"
                      fit="contain"
                      class="gallery-img"
                      :preview-src-list="[getOutputMediaUrl(frame)]"
                      preview-teleported
                    />
                    <div class="text-delete-btn" @click.stop="removeFrame(index)">删除</div>
                  </div>
                </div>

                <el-button type="primary" class="generate-btn" :loading="generatingReport" @click="submitSelectedFrames">
                  {{ generatingReport ? '综合分析中...' : '综合分析' }}
                </el-button>
              </div>

              <!-- 状态二：图片模式，或视频模式且已生成报告 -> 收起画廊，全屏展示报告文本 -->
              <div v-else class="ai-report-body">
                <div v-if="record?.ai_report?.findings">
                  <div class="section-title">【超声所见】</div>
                  <div class="section-text">{{ record.ai_report.findings }}</div>

                  <div class="section-title">【超声提示】</div>
                  <ul class="tips-list">
                    <li v-for="(imp, idx) in record.ai_report.impression" :key="'imp-'+idx">{{ imp }}</li>
                  </ul>

                  <div class="section-title">【诊疗建议】</div>
                  <ul class="tips-list">
                    <li v-for="(rec, idx) in record.ai_report.recommendations" :key="'rec-'+idx">{{ rec }}</li>
                  </ul>
                  <div class="disclaimer-text">{{ record.ai_report.disclaimer }}</div>
                </div>
                <div v-else v-html="reportHtml"></div>
              </div>
            </div>
          </el-card>
        </el-col>

      </el-row>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount, computed, nextTick } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ArrowLeft,Film } from '@element-plus/icons-vue'
import axios from 'axios'
import * as echarts from 'echarts'
import { ElMessage, ElNotification } from 'element-plus'

const route = useRoute()
const router = useRouter()
const recordId = route.params.id
const apiBaseUrl = 'http://localhost:5001'
const generatingReport = ref(false)
const doctorId = ref(localStorage.getItem('doctorId') || 'doc2026001')
const loading = ref(false)
const record = ref(null)
const chartRef = ref(null)
let myChart = null

const galleryFrames = ref([])

const isReportGenerated = computed(() => !!record.value?.ai_report)
const candidateFrames = computed(() => record.value?.stats?.candidate_frames || [])

const getFullUrl = (path) => {
  if (!path) return ''
  if (path.startsWith('data:')) return path
  return path.startsWith('http') ? path : `${apiBaseUrl}${path}`
}

const getMediaUrl = (filename) => {
  return `${apiBaseUrl}/api/uploads/${filename}`
}

const getOutputMediaUrl = (filename) => {
  return `${apiBaseUrl}/api/output/${filename}`
}

const getPreviewVideoUrl = (filename) => {
  return `${apiBaseUrl}/api/output/preview_${filename}.mp4`
}

const fetchDetail = async () => {
  loading.value = true
  try {
    const res = await axios.get(`${apiBaseUrl}/api/history?t=${new Date().getTime()}`, {
      withCredentials: true
    })
    if (res.data.success) {
      const current = res.data.data.find(item => item.id == recordId)
      if (current) {
        record.value = current

        if (current.ai_report?.selected_frames) {
          galleryFrames.value = [...current.ai_report.selected_frames];
        }
        else if (current.stats?.candidate_frames) {
          galleryFrames.value = [...current.stats.candidate_frames];
        }
        initChart()
      }
    }
  } catch (e) {
    console.error("加载记录失败:", e)
  } finally {
    loading.value = false
  }
}

const removeFrame = (index) => {
  galleryFrames.value.splice(index, 1);
  if (galleryFrames.value.length === 0) {
    ElMessage.warning('画廊已清空！请至少保留一张有效切面。');
  }
}

const submitSelectedFrames = async () => {
  if (galleryFrames.value.length === 0) {
    ElMessage.warning('请至少在画廊中保留一张有效切面！');
    return;
  }

  generatingReport.value = true
  ElMessage.info('系统正在对保留切面进行分割测量，请稍候...');

  const payload = {
    record_id: record.value.id,
    age: 28,
    pixels_per_cm: 80,
    selected_frames: galleryFrames.value
  }

  try {
    const res = await axios.post(`${apiBaseUrl}/api/report/generate_from_candidates`, payload, {
      withCredentials: true
    })
    if (res.data.success) {
      ElNotification({ title: '诊断完成', message: `基于保留切面的测量图已成功出具。`, type: 'success' })
      await fetchDetail()
    } else {
      throw new Error(res.data.error || '生成失败')
    }
  } catch (e) {
    ElMessage.error('报告生成失败: ' + (e.message || '系统错误'))
  } finally {
    generatingReport.value = false
  }
}

const formattedDate = computed(() => {
  if (!record.value || !record.value.date) return '--'
  return record.value.date.split(' ')[0]
})

const follicleTableData = computed(() => {
  let f = []

  if (record.value?.type === 'video' && record.value?.ai_report?.best_measurements) {
    f = record.value.ai_report.best_measurements.follicle || []
  } else {
    f = record.value?.measurements?.follicle || []
  }

  return f.map(item => {
    const area = ((Math.PI * parseFloat(item.major_axis_mm) * parseFloat(item.minor_axis_mm)) / 400).toFixed(2)
    return {...item, area: area}
  }).sort((a, b) => parseFloat(b.major_axis_mm) - parseFloat(a.major_axis_mm))
})

const reportHtml = computed(() => {
  if (!record.value) return ''
  const f = follicleTableData.value
  let ov = record.value.measurements?.ovary?.[0]

  if (record.value?.type === 'video' && record.value?.ai_report?.best_measurements) {
    ov = record.value.ai_report.best_measurements.ovary?.[0]
  }

  const ovArea = ov ? ((Math.PI * ov.major_axis_mm * ov.minor_axis_mm) / 400).toFixed(2) : "0.00"

  return `
    <div class="report-text-body">
      <p>该切面探及卵巢结构。经系统对关键切面进行分割测量，共检出卵泡 <span class="highlight-num">${f.length}</span> 个。</p>
      <p>最大卵泡长径为 <span class="highlight-num">${f[0]?.major_axis_mm || 0}</span> mm。</p>
      <p>卵巢预估面积约为 <span class="highlight-num">${ovArea}</span> cm²。</p>
      <p class="conclusion"><strong>【诊疗建议】</strong><br/>建议尽早结合临床内分泌指标综合评估排卵时机，并为制定诊疗方案提供依据。</p>
    </div>
  `
})

const initChart = () => {
  nextTick(() => {
    setTimeout(() => {
      if (!chartRef.value || record.value?.type === 'video') return
      if (myChart) myChart.dispose()

      myChart = echarts.init(chartRef.value)
      const follicles = record.value.measurements?.follicle || []
      const bins = {'<10': 0, '10-15': 0, '15-20': 0, '>20': 0}

      follicles.forEach(f => {
        const d = parseFloat(f.major_axis_mm)
        if (d < 10) bins['<10']++
        else if (d < 15) bins['10-15']++
        else if (d <= 20) bins['15-20']++
        else bins['>20']++
      })

      const colors = ['#f4b04f', '#db5a5f', '#4cb372', '#7fb2ff']

      myChart.setOption({
        grid: {top: 30, bottom: 20, left: 30, right: 10},
        xAxis: {type: 'category', data: Object.keys(bins), axisLabel: {fontSize: 12}},
        yAxis: {type: 'value', minInterval: 1, splitLine: {lineStyle: {type: 'dashed', color: '#eee'}}},
        series: [{
          data: Object.values(bins).map((val, idx) => ({value: val, itemStyle: {color: colors[idx % colors.length]}})),
          type: 'bar',
          barWidth: '40%',
          itemStyle: {borderRadius: [4, 4, 0, 0]},
          label: {show: true, position: 'top', color: '#666'}
        }],
        tooltip: {trigger: 'axis', backgroundColor: 'rgba(255, 255, 255, 0.9)'}
      })

      window.addEventListener('resize', handleResize)
    }, 150)
  })
}

const handleResize = () => {
  if (myChart) myChart.resize()
}

const goBack = () => router.push('/ReportList')

onMounted(() => {
  fetchDetail()
})

onBeforeUnmount(() => {
  window.removeEventListener('resize', handleResize)
  if (myChart) {
    myChart.dispose()
    myChart = null
  }
})
</script>

<style scoped>
.workstation-container { padding: 16px; background-color: #f0f2f5; height: 100vh; display: flex; flex-direction: column; box-sizing: border-box; }
.sys-header { background-color: #7fb2ff; height: 56px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center; padding: 0 25px; margin-bottom: 16px; box-shadow: 0 2px 10px rgba(127, 178, 255, 0.3); position: relative; flex-shrink: 0; }
.header-left, .header-right { display: flex; align-items: center; gap: 15px; }
.header-center { position: absolute; left: 50%; transform: translateX(-50%); display: flex; align-items: center; }
.info-item { font-size: 14px; color: #ffffff; margin-right: 24px; font-weight: 500; }
.info-item .label { color: #909399; font-weight: normal; }
.report-date { font-size: 14px; color: #ffffff; margin-right: 20px; display: flex; align-items: center; gap: 6px; }
.custom-btn { display: inline-flex; align-items: center; gap: 6px; background-color: #ffffff !important; color: #7fb2ff !important; border: none !important; font-weight: 600; border-radius: 4px; }
.custom-btn:hover { background-color: #f0f5ff !important; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
.workspace-body { flex: 1; overflow: hidden; }
.full-height-row { height: 100%; }
.layout-col { height: 100%; display: flex; flex-direction: column; }

.panel-card { border: 1px solid #c6defd !important; border-radius: 8px; display: flex; flex-direction: column; background-color: #ffffff; box-shadow: none !important; }
:deep(.panel-card .el-card__header) { padding: 16px 16px 10px 16px; border-bottom: none !important; background-color: transparent !important; }
:deep(.panel-card .el-card__body) { flex: 1; padding: 16px; overflow: hidden; display: flex; flex-direction: column; }
.panel-title { font-size: 16px; font-weight: bold; color: #303133; text-align: center; padding-left: 0; letter-spacing: 1px; width: 100%; display: flex; align-items: center; justify-content: center; }

.upper-card { height: 55%; margin-bottom: 16px; }
.lower-card { height: calc(45% - 16px); }
.full-card { height: 100%; }

.dicom-viewer {
  background-color: transparent;
  border-radius: 0;
  width: calc(100% + 32px);
  margin: -16px;
  flex: 1;
  display: flex;
  justify-content: center;
  align-items: center;
  overflow: hidden;
  transform: translateZ(0);
  will-change: transform;
}

.viewer-img {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}
.echarts-container { width: 100%; height: 100%; }
.custom-table { border-radius: 4px; border: 1px solid #ebeef5; }

.stats-split-container { width: 100%; height: 100%; overflow: hidden; }
.rep-frame-box-full {
  width: 100%;
  height: 100%;
  border-radius: 6px;
  display: flex;
  justify-content: center;
  align-items: center;
  overflow: hidden;
}
.full-rep-img { width: 100%; height: 100%; object-fit: contain; }

.waiting-analysis-container {
  width: 100%;
  height: 100%;
  display: flex;
  justify-content: center;
  align-items: center;
  color: #c0c4cc;
  font-size: 12px;
}

.relative-title {
  position: relative;
}

.header-action-right {
  position: absolute;
  right: 0;
  top: 50%;
  transform: translateY(-50%);
  display: flex;
}

.film-popover-btn {
  box-shadow: 0 2px 6px rgba(103, 194, 58, 0.2);
}


.report-content {
  flex: 1;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}


.full-gallery-container {
  display: flex;
  flex-direction: column;
  height: 100%;
  width: 100%;
}
.gallery-scroll-area {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 15px;
  margin-bottom: 15px;
  padding-right: 5px;
}
.gallery-item {
  position: relative;
  border: 2px solid transparent;
  border-radius: 6px;
  overflow: hidden;
  transition: all 0.3s;
  height: auto;
  flex-shrink: 0;
}

.gallery-item:hover {
  border-color: #409eff;
  transform: translateY(-2px);
  box-shadow: 0 4px 12px rgba(64, 158, 255, 0.3);
}

.gallery-img {
  width: 100%;
  height: auto;
  display: block;
}
.generate-btn {
  width: 100%;
  border-radius: 6px;
  font-weight: bold;
  letter-spacing: 1px;
  flex-shrink: 0; }

.text-delete-btn {
  position: absolute;
  top: 8px;
  right: 8px;
  padding: 2px 12px;
  font-size: 12px;
  font-weight: 500;
  color: #f56c6c;
  background-color: transparent;
  border: 1px solid #f56c6c;
  border-radius: 14px;
  cursor: pointer;
  opacity: 0; /* 默认隐藏 */
  transition: opacity 0.2s ease;
  user-select: none;
  z-index: 10;
}

.gallery-item:hover .text-delete-btn {
  opacity: 1;
}

.text-delete-btn:hover {
  opacity: 1;
}

.ai-report-body {
  flex: 1;
  overflow-y: auto;
  padding-right: 8px;
}
.section-title { font-weight: bold; color: #303133; margin: 0px 0 8px 0; font-size: 15px; }
.section-text { color: #606266; line-height: 1.6; font-size: 14px; margin-bottom: 15px; text-indent: 2em; }
.tips-list { padding-left: 20px; color: #606266; font-size: 14px; line-height: 1.6; margin-bottom: 15px; }
.disclaimer-text { font-size: 12px; color: #909399; margin-top: 15px; padding: 10px; background-color: #f4f4f5; border-radius: 4px; }

/* 悬浮 Popover 内部样式 */
.popover-gallery-scroll {
  max-height: 400px;
  overflow-y: auto;
  padding: 5px;
}
.popover-gallery-item {
  background-color: #000;
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 10px;
  height: 120px;
}
.popover-img { width: 100%; height: 100%; object-fit: contain; }

:deep(.report-text-body p) { line-height: 1.8; color: #303133; font-size: 15px; margin-bottom: 16px; }
:deep(.highlight-num) { font-size: 18px; color: #409eff; font-weight: 600; margin: 0 4px; }
:deep(.conclusion) { background-color: #f4f4f5; padding: 12px; border-radius: 6px; color: #606266; margin-top: 24px; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-thumb { background-color: #c0c4cc; border-radius: 4px; }
::-webkit-scrollbar-track { background-color: transparent; }
</style>