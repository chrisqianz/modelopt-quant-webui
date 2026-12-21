/**
 * 量化区：20 字段表单（分区卡片）+ 命令预览（逐字节对 golden）+ 启动/中止。
 * 默认值：bootstrap.defaults 覆盖 schema 默认；每数据集条数默认 calib_size。
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { Copy, Play, Plus, Trash2, Wand2 } from 'lucide-react'
import { api } from '../api/endpoints'
import type {
  Bootstrap, LocalModel, PreviewResult, QuantizeParams,
} from '../api/types'
import { useToast } from '../components/ToastProvider'
import ConfirmModal from '../components/ConfirmModal'
import ProgressCard from '../components/ProgressCard'
import LogPanel from '../components/LogPanel'
import { useJobStream } from '../hooks/useJobStream'

interface FormState {
  model: string
  trust_remote_code: boolean
  qformat: string
  recipe: string
  kv_cache_qformat: string
  datasets: string[]
  sizes: Record<string, string>
  custom: { name: string; size: string }[]
  calib_seq: string
  calib_with_images: boolean
  export_path: string
  batch_size: string
  device: string
  gpu_max_mem_percentage: string
  attn_implementation: string
  use_fsdp2: boolean
  cpu_offload: boolean
  low_memory_mode: boolean
  skip_generate: boolean
  use_seq_device_map: boolean
  extra_args: string
}

function buildInitialForm(data: Bootstrap | null): FormState {
  const d = (data?.defaults ?? {}) as Record<string, unknown>
  const num = (v: unknown, fallback: number) =>
    typeof v === 'number' && Number.isFinite(v) ? v : fallback
  const str = (v: unknown, fallback: string) => (typeof v === 'string' ? v : fallback)
  return {
    model: '',
    trust_remote_code: false,
    qformat: str(d.qformat, 'nvfp4'),
    recipe: '',
    kv_cache_qformat: str(d.kv_cache_qformat, 'none'),
    datasets: [],
    sizes: {},
    custom: [],
    calib_seq: String(num(d.calib_seq, 512)),
    calib_with_images: false,
    export_path: '',
    batch_size: '1',
    device: 'cuda',
    gpu_max_mem_percentage: '0',
    attn_implementation: 'sdpa',
    use_fsdp2: false,
    cpu_offload: false,
    low_memory_mode: false,
    skip_generate: false,
    use_seq_device_map: false,
    extra_args: '',
  }
}

// 表单持久化：上次填的模型/格式/数据集留在 localStorage，切视图或刷新不丢；
// 恢复时逐字段校验类型，坏数据一律丢弃回默认值。
const FORM_KEY = 'mo-quant-form-v1'

function loadSaved(): Partial<FormState> | null {
  try {
    const raw = localStorage.getItem(FORM_KEY)
    if (!raw) return null
    const v = JSON.parse(raw) as Record<string, unknown>
    const out: Partial<FormState> = {}
    const isStr = (x: unknown): x is string => typeof x === 'string'
    const isBool = (x: unknown): x is boolean => typeof x === 'boolean'
    if (isStr(v.model)) out.model = v.model
    if (isBool(v.trust_remote_code)) out.trust_remote_code = v.trust_remote_code
    if (isStr(v.qformat)) out.qformat = v.qformat
    if (isStr(v.recipe)) out.recipe = v.recipe
    if (isStr(v.kv_cache_qformat)) out.kv_cache_qformat = v.kv_cache_qformat
    if (Array.isArray(v.datasets) && v.datasets.every(isStr)) out.datasets = v.datasets
    if (v.sizes && typeof v.sizes === 'object' && !Array.isArray(v.sizes)) {
      const sizes: Record<string, string> = {}
      for (const [k, val] of Object.entries(v.sizes as Record<string, unknown>)) {
        if (isStr(val)) sizes[k] = val
      }
      out.sizes = sizes
    }
    if (Array.isArray(v.custom)) {
      out.custom = v.custom
        .filter((c): c is Record<string, unknown> => !!c && typeof c === 'object')
        .map((c) => ({ name: isStr(c.name) ? c.name : '', size: isStr(c.size) ? c.size : '' }))
    }
    for (const k of ['calib_seq', 'export_path', 'batch_size', 'device',
      'gpu_max_mem_percentage', 'attn_implementation', 'extra_args'] as const) {
      if (isStr(v[k])) out[k] = v[k] as never
    }
    for (const k of ['calib_with_images', 'use_fsdp2', 'cpu_offload',
      'low_memory_mode', 'skip_generate', 'use_seq_device_map'] as const) {
      if (isBool(v[k])) out[k] = v[k] as never
    }
    return Object.keys(out).length ? out : null
  } catch {
    return null
  }
}

export default function QuantizeView({ data, onModelChange }: {
  data: Bootstrap | null
  onModelChange?: (model: string, qformat: string) => void
}) {
  const dirtyRef = useRef(false)
  const defaultsAppliedRef = useRef(false)
  const hadSavedRef = useRef(false)
  const [form, setForm] = useState<FormState>(() => {
    const saved = loadSaved()
    hadSavedRef.current = !!saved
    return saved ? { ...buildInitialForm(data), ...saved } : buildInitialForm(data)
  })
  const [models, setModels] = useState<LocalModel[]>([])
  const [showAllModels, setShowAllModels] = useState(false)
  const [preview, setPreview] = useState<PreviewResult | null>(null)
  const [previewErr, setPreviewErr] = useState('')
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [jobId, setJobId] = useState<string | null>(null)
  const [jobState, setJobState] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const toast = useToast()
  const stream = useJobStream(jobId, jobState)

  // 首屏数据到位后补 C2 模型列表（datalist 自动补全）
  useEffect(() => {
    void (async () => {
      try {
        const r = await api.modelsLocal()
        setModels(r.models)
      } catch { /* C2 不可用不阻塞 */ }
    })()
  }, [])

  // 模型/量化格式变化时上报 App，供「显存估算」面板带入初值
  useEffect(() => {
    if (onModelChange) onModelChange(form.model, form.qformat)
  }, [form.model, form.qformat, onModelChange])

  const set = <K extends keyof FormState>(k: K, v: FormState[K]) => {
    dirtyRef.current = true
    setForm((f) => ({ ...f, [k]: v }))
  }

  // 首屏 data 到位后补 bootstrap.defaults（qformat / kv / calib_seq）：
  // useState 初始器跑在 data=null 时拿不到，之前默认值从未生效。
  // 只在用户没改过、且没恢复过上次表单时补一次。
  useEffect(() => {
    if (defaultsAppliedRef.current || dirtyRef.current || hadSavedRef.current) return
    const d = data?.defaults
    if (!d) return
    defaultsAppliedRef.current = true
    const num = (v: unknown, fb: number) =>
      typeof v === 'number' && Number.isFinite(v) ? v : fb
    setForm((f) => ({
      ...f,
      qformat: typeof d.qformat === 'string' ? d.qformat : f.qformat,
      kv_cache_qformat:
        typeof d.kv_cache_qformat === 'string' ? d.kv_cache_qformat : f.kv_cache_qformat,
      calib_seq: String(num(d.calib_seq, parseInt(f.calib_seq, 10) || 512)),
    }))
  }, [data])

  // 表单变化即存 localStorage，下次打开直接接上次的参数。
  useEffect(() => {
    try { localStorage.setItem(FORM_KEY, JSON.stringify(form)) } catch { /* 配额满等忽略 */ }
  }, [form])

  const vocab = data?.vocab
  const recipes = data?.recipes?.recipes ?? []
  const [recipeCustom, setRecipeCustom] = useState(false)
  const recipeSel = recipes.find((r) => r.name === form.recipe.trim())
  // 扫描失败/空清单退回纯文本（旧行为）；已填但不在菜单里也显输入框
  const showRecipeInput = recipeCustom || recipes.length === 0
  // 菜单里选了 recipe → hf_ptq 走 recipe.quantize，--qformat 不传、
  // --kv_cache_qformat 被 PTQ recipe 忽略（hf_ptq.py 帮助文本明说），置灰防误导。
  // 自定义路径模式不置灰：手写 AutoQuantize 配方仍可能用到 kv fallback。
  const recipeFromMenu = !!form.recipe && !showRecipeInput
    || (!!form.recipe.trim() && !recipeSel)
  const unmappedFlags = data?.capabilities?.unmapped ?? [] // 逃生口：本版本有、无控件的 flag
  const defaultSize = String(
    typeof data?.defaults?.calib_size === 'number' ? data.defaults.calib_size : 1024,
  )

  const sizeOf = (ds: string) => form.sizes[ds] ?? defaultSize

  const toParams = (): QuantizeParams => ({
    model: form.model.trim(),
    trust_remote_code: form.trust_remote_code,
    qformat: form.qformat,
    recipe: form.recipe.trim(),
    kv_cache_qformat: form.kv_cache_qformat,
    datasets: form.datasets,
    dataset_sizes: Object.fromEntries(
      form.datasets.map((d) => [d, parseInt(sizeOf(d), 10) || 1024]),
    ),
    custom_datasets: form.custom
      .filter((c) => c.name.trim())
      .map((c) => [c.name.trim(), parseInt(c.size || '1024', 10) || 1024]),
    calib_seq: parseInt(form.calib_seq, 10) || 512,
    calib_with_images: form.calib_with_images,
    export_path: form.export_path.trim(),
    batch_size: parseInt(form.batch_size, 10) || 1,
    device: form.device,
    gpu_max_mem_percentage: parseFloat(form.gpu_max_mem_percentage) || 0,
    attn_implementation: form.attn_implementation,
    use_fsdp2: form.use_fsdp2,
    cpu_offload: form.cpu_offload,
    low_memory_mode: form.low_memory_mode,
    skip_generate: form.skip_generate,
    use_seq_device_map: form.use_seq_device_map,
    extra_args: form.extra_args,
  })

  const canPreview = !!form.model.trim() && !!form.qformat && form.datasets.length > 0

  const doPreview = useCallback(async () => {
    setPreviewErr('')
    try {
      const r = await api.preview(toParams())
      setPreview(r)
    } catch (e) {
      setPreview(null)
      setPreviewErr(e instanceof Error ? e.message : String(e))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [form])

  // 表单可预览时自动刷预览（防抖 600ms），不用再点「命令预览」。
  useEffect(() => {
    if (!canPreview || jobId) return
    const t = setTimeout(() => void doPreview(), 600)
    return () => clearTimeout(t)
  }, [canPreview, doPreview, jobId])

  const doStart = async () => {
    setBusy(true)
    try {
      const r = await api.quantize(toParams())
      if (r.warn_gpu) {
        setConfirmOpen(true)
        return
      }
      setJobId(r.job_id)
      setJobState(r.job.state)
    } catch (e) {
      toast.show(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  const onAbort = async () => {
    if (!jobId) return
    try {
      await api.abort(jobId)
      toast.show('中止信号已发送')
      setJobState('aborted')
    } catch (e) {
      toast.show(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      toast.show('已复制命令')
    } catch {
      toast.show('复制失败', 'error')
    }
  }

  const running = jobId && (jobState === 'running' || jobState === 'starting' ||
    (stream.state === 'running' || stream.state === 'starting'))

  const capErr = preview?.caps_error || ''

  return (
    <div className="w-full space-y-4">
      {jobId && running ? (
        // 运行态：进度 + 日志 + 中止
        <div className="space-y-3">
          <ProgressCard progress={stream.progress} state={stream.state ?? jobState} />
          <LogPanel text={stream.log} />
          <div className="flex justify-end">
            <button
              onClick={() => void onAbort()}
              className="px-4 py-1.5 rounded-lg text-[12px] font-medium bg-rose-600/80 text-white hover:bg-rose-500"
            >
              中止任务
            </button>
          </div>
        </div>
      ) : (
        <>
          {/* ① 模型 */}
          <Card title="模型">
            <div className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-3 items-center">
              <Field label="模型路径 / HF id" full>
                <input
                  list="local-models"
                  value={form.model}
                  onChange={(e) => set('model', e.target.value)}
                  placeholder="Qwen/Qwen2.5-1.5B-Instruct 或 /abs/path"
                  className={inputCls}
                />
                <datalist id="local-models">
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>{m.size}</option>
                  ))}
                </datalist>
              </Field>
              {models.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  <span className="text-[11px] text-slate-500 self-center">本机缓存：</span>
                  {(showAllModels ? models : models.slice(0, 8)).map((m) => {
                    const selected = form.model.trim() === m.id
                    return (
                      <button
                        key={m.id}
                        type="button"
                        title={`${m.id}（${m.size || '未知大小'}${m.revision ? '，rev ' + m.revision.slice(0, 12) : ''}${m.stub ? '，空壳' : ''}）`}
                        onClick={() => set('model', m.id)}
                        className={`flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-mono border transition-colors ${
                          selected
                            ? 'border-violet-500 bg-violet-500/15 text-violet-300'
                            : m.stub
                              ? 'border-slate-800 bg-slate-900 text-slate-500 hover:text-slate-400'
                              : 'border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800 hover:border-slate-600'
                        }`}
                      >
                        {m.id}
                        {m.stub && (
                          <span className="px-1 rounded bg-slate-700/60 text-[10px] text-slate-400">空壳</span>
                        )}
                      </button>
                    )
                  })}
                  {models.length > 8 && (
                    <button
                      type="button"
                      onClick={() => setShowAllModels((v) => !v)}
                      className="px-2 py-0.5 rounded-md text-[11px] text-cyan-400 hover:text-cyan-300 border border-cyan-800/40"
                    >
                      {showAllModels ? '收起' : `全部 ${models.length} 个`}
                    </button>
                  )}
                </div>
              )}
              <Toggle label="trust_remote_code" checked={form.trust_remote_code}
                onChange={(v) => set('trust_remote_code', v)} />
            </div>
          </Card>

          {/* ② 量化 */}
          <Card title="量化">
            <div className="grid grid-cols-2 gap-x-4 gap-y-3">
              <Field label="量化格式（qformat）">
                <select value={form.qformat} onChange={(e) => set('qformat', e.target.value)} disabled={recipeFromMenu}
                  className={recipeFromMenu ? inputCls + ' opacity-40' : inputCls}>
                  {(vocab?.qformats ?? []).map((q) => <option key={q} value={q}>{q}</option>)}
                </select>
              </Field>
              <Field label="KV 量化">
                <select value={form.kv_cache_qformat} onChange={(e) => set('kv_cache_qformat', e.target.value)} disabled={recipeFromMenu}
                  className={recipeFromMenu ? inputCls + ' opacity-40' : inputCls}>
                  {(vocab?.kv ?? []).map(([name, value]) => (
                    <option key={name} value={value}>{name}</option>
                  ))}
                </select>
              </Field>
              {recipeFromMenu && (
                <p className="col-span-2 text-[11px] leading-snug text-amber-400/90">
                  已选 recipe：量化格式与 KV 量化由 recipe 自身定义（名字里的 kv_fp8 / kv_none 就是变体），以上两项已忽略
                </p>
              )}
              <Field label="recipe（可选）" full>
                {showRecipeInput ? (
                  <div className="flex items-center gap-2">
                    <input value={form.recipe} onChange={(e) => set('recipe', e.target.value)}
                      placeholder="留空 = 默认 recipe；或填 GPU 机上的 YAML 绝对路径" className={inputCls} />
                    {recipes.length > 0 && (
                      <button type="button" className="shrink-0 text-[11px] text-sky-400 hover:underline"
                        onClick={() => { setRecipeCustom(false); set('recipe', '') }}>
                        从菜单选
                      </button>
                    )}
                  </div>
                ) : (
                  <select value={form.recipe}
                    onChange={(e) => {
                      const v = e.target.value
                      if (v === '__custom__') { setRecipeCustom(true); set('recipe', ''); return }
                      set('recipe', v)
                    }}
                    className={inputCls}>
                    <option value="">默认（走 qformat 预设）</option>
                    {recipes.map((r) => r.group).filter((g, i, a) => a.indexOf(g) === i).map((g) => (
                      <optgroup key={g} label={g}>
                        {recipes.filter((r) => r.group === g).map((r) => (
                          <option key={r.name} value={r.name} title={`${r.name}${r.description ? ` — ${r.description}` : ''}`}>
                            {r.name.split('/').pop()}
                          </option>
                        ))}
                      </optgroup>
                    ))}
                    <option value="__custom__">✏️ 自定义（手写 YAML 路径）…</option>
                  </select>
                )}
                {recipeSel?.description && (
                  <p className="mt-1 text-[11px] leading-snug text-zinc-500">{recipeSel.description}</p>
                )}
                {data?.recipes?.error && (
                  <p className="mt-1 text-[11px] text-amber-400/80">recipe 菜单不可用（{data.recipes.error}），可直接填路径</p>
                )}
              </Field>
            </div>
          </Card>

          {/* ③ 校准 */}
          <Card title="校准数据集">
            {vocab?.combos && Object.keys(vocab.combos).length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pb-1">
                <span className="text-[11px] text-slate-500">官方组合一键套用：</span>
                {Object.entries(vocab.combos).map(([name, desc]) => {
                  const members = (vocab.combo_members?.[name] ?? []).filter(
                    (k) => (vocab.datasets ?? []).some((d) => d.key === k),
                  )
                  const active =
                    members.length > 0 &&
                    members.length === form.datasets.length &&
                    members.every((k) => form.datasets.includes(k))
                  return (
                    <button
                      key={name}
                      type="button"
                      title={desc}
                      onClick={() => set('datasets', members)}
                      className={`px-2 py-0.5 rounded-md text-[11px] font-mono border transition-colors ${
                        active
                          ? 'border-violet-500 bg-violet-500/15 text-violet-200'
                          : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-violet-500/60'
                      }`}
                    >
                      {name}（{members.length}）
                    </button>
                  )
                })}
              </div>
            )}
            <div className="space-y-2">
              {(vocab?.datasets ?? []).map((d) => {
                const on = form.datasets.includes(d.key)
                return (
                  <div key={d.key} className="flex items-center gap-3">
                    <input
                      type="checkbox"
                      checked={on}
                      onChange={() =>
                        set('datasets', on ? form.datasets.filter((x) => x !== d.key)
                          : [...form.datasets, d.key])
                      }
                      className="accent-violet-500"
                    />
                    <span className="text-[13px] text-slate-200 w-40 font-mono">{d.key}</span>
                    <span className="text-[12px] text-slate-500 truncate flex-1">{d.desc}</span>
                    {d.gated && (
                      <span
                        title="gated 数据集：先在 HF 网页同意条款，再在「系统设置与日志」填 HF_TOKEN（或 GPU 机 hf auth login）"
                        className="shrink-0 px-1.5 py-0.5 rounded-md text-[10px] font-medium bg-amber-500/10 border border-amber-500/30 text-amber-300"
                      >
                        ⚠ 需授权
                      </span>
                    )}
                    {on && (
                      <input
                        value={sizeOf(d.key)}
                        onChange={(e) => set('sizes', { ...form.sizes, [d.key]: e.target.value })}
                        className="w-20 px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 font-mono text-[12px] text-slate-100 outline-none focus:border-violet-500/60"
                      />
                    )}
                  </div>
                )
              })}
              {/* 自定义数据集行 */}
              {form.custom.map((c, i) => (
                <div key={i} className="flex items-center gap-3">
                  <span className="w-5" />
                  <input
                    value={c.name}
                    onChange={(e) => {
                      const next = [...form.custom]
                      next[i] = { ...c, name: e.target.value }
                      set('custom', next)
                    }}
                    placeholder="名称"
                    className="w-40 px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 font-mono text-[12px] text-slate-100 outline-none focus:border-violet-500/60"
                  />
                  <input
                    value={c.size}
                    onChange={(e) => {
                      const next = [...form.custom]
                      next[i] = { ...c, size: e.target.value }
                      set('custom', next)
                    }}
                    placeholder="条数"
                    className="w-20 px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 font-mono text-[12px] text-slate-100 outline-none focus:border-violet-500/60"
                  />
                  <button
                    onClick={() => set('custom', form.custom.filter((_, j) => j !== i))}
                    className="text-slate-600 hover:text-rose-400"
                    title="删除行"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
              <button
                onClick={() => set('custom', [...form.custom, { name: '', size: defaultSize }])}
                className="flex items-center gap-1.5 text-[12px] text-violet-400 hover:text-violet-300"
              >
                <Plus size={13} /> 添加自定义数据集
              </button>
              <div className="grid grid-cols-2 gap-x-4 gap-y-3 pt-2 border-t border-slate-800/60">
                <Field label="calib_seq">
                  <input value={form.calib_seq} onChange={(e) => set('calib_seq', e.target.value)}
                    className={inputCls} />
                </Field>
                <Toggle label="calib_with_images" checked={form.calib_with_images}
                  onChange={(v) => set('calib_with_images', v)} />
              </div>
            </div>
          </Card>

          {/* ④ 导出/资源 */}
          <Card title="导出与资源">
            <div className="grid grid-cols-2 gap-x-4 gap-y-3">
              <Field label="export_path（可选）" full>
                <input value={form.export_path} onChange={(e) => set('export_path', e.target.value)}
                  placeholder="留空 = 模型名_ptq 默认目录" className={inputCls} />
              </Field>
              <Field label="batch_size">
                <input value={form.batch_size} onChange={(e) => set('batch_size', e.target.value)}
                  className={inputCls} />
              </Field>
              <Field label="device">
                <input value={form.device} onChange={(e) => set('device', e.target.value)} className={inputCls} />
              </Field>
              <Field label="gpu_max_mem_percentage（0=不限制）">
                <input value={form.gpu_max_mem_percentage}
                  onChange={(e) => set('gpu_max_mem_percentage', e.target.value)} className={inputCls} />
              </Field>
            </div>
          </Card>

          {/* ⑤ 高级 */}
          <details className="rounded-2xl bg-slate-900/60 border border-slate-800">
            <summary className="px-4 py-3 text-[13px] font-semibold text-slate-300 cursor-pointer select-none">
              高级参数
            </summary>
            <div className="px-4 pb-4 grid grid-cols-2 gap-x-4 gap-y-3">
              <Field label="attn_implementation">
                <select value={form.attn_implementation}
                  onChange={(e) => set('attn_implementation', e.target.value)} className={inputCls}>
                  <option value="sdpa">sdpa</option>
                  <option value="eager">eager</option>
                  <option value="flash_attention_2">flash_attention_2</option>
                </select>
              </Field>
              <div className="space-y-2 pt-5">
                <Toggle label="use_fsdp2" checked={form.use_fsdp2} onChange={(v) => set('use_fsdp2', v)} />
                <Toggle label="cpu_offload" checked={form.cpu_offload} onChange={(v) => set('cpu_offload', v)} />
                <Toggle label="low_memory_mode" checked={form.low_memory_mode} onChange={(v) => set('low_memory_mode', v)} />
                <Toggle
                  label="use_seq_device_map（device_map=sequential 逐层上卡，配 gpu_max_mem 预算）"
                  checked={form.use_seq_device_map}
                  onChange={(v) => set('use_seq_device_map', v)}
                />
                <Toggle label="skip_generate" checked={form.skip_generate} onChange={(v) => set('skip_generate', v)} />
              </div>
              <Field label="extra_args（逃生口：原样拼到命令尾；禁止 ; 与 &&）" full>
                {unmappedFlags.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 mb-2">
                    <span className="text-[11px] text-slate-500 self-center">本版本未映射的参数（点击加入附加参数）：</span>
                    {unmappedFlags.map((f) => {
                      const added = form.extra_args.includes(f)
                      return (
                        <button
                          key={f}
                          type="button"
                          disabled={added}
                          title={added ? '已在附加参数里' : `点击填入 ${f}`}
                          onClick={() => {
                            const cur = form.extra_args.trim()
                            set('extra_args', cur ? `${cur} ${f}` : f)
                          }}
                          className={`px-2 py-0.5 rounded-md text-[11px] font-mono border transition-colors ${
                            added
                              ? 'border-slate-800 bg-slate-900 text-slate-600 cursor-default'
                              : 'border-cyan-800/60 bg-slate-900 text-cyan-300 hover:bg-slate-800 hover:border-cyan-600'
                          }`}
                        >
                          {f}
                        </button>
                      )
                    })}
                  </div>
                )}
                <input value={form.extra_args} onChange={(e) => set('extra_args', e.target.value)}
                  className={inputCls + ' font-mono'} placeholder="留空" />
              </Field>
            </div>
          </details>

          {/* 操作区 */}
          <div className="flex items-center gap-3">
            <button
              onClick={() => void doPreview()}
              disabled={!canPreview}
              className="flex items-center gap-1.5 px-4 py-2 rounded-xl text-[13px] font-medium bg-slate-800 text-slate-200 hover:bg-slate-700 disabled:opacity-40"
            >
              <Wand2 size={14} /> 命令预览
            </button>
            <button
              onClick={() => void doStart()}
              disabled={!canPreview || busy}
              className="flex items-center gap-1.5 px-5 py-2 rounded-xl text-[13px] font-medium bg-violet-600 text-white hover:bg-violet-500 disabled:opacity-40"
            >
              <Play size={14} /> 开始量化
            </button>
            {!canPreview && (
              <span className="text-[12px] text-slate-500">需填模型 + 选至少一个校准数据集</span>
            )}
          </div>

          {/* 预览结果 */}
          {previewErr && (
            <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-500/30 text-[12px] text-rose-300 font-mono whitespace-pre-wrap">
              {previewErr}
            </div>
          )}
          {preview && (
            <div className="space-y-2">
              {capErr && (
                <div className="p-3 rounded-xl bg-amber-950/40 border border-amber-500/30 text-[12px] text-amber-300">
                  capabilities 扫描失败：{capErr}（未做 flag 差集校验，请自行核对命令）
                </div>
              )}
              <div className="rounded-2xl border border-slate-800 bg-slate-950 overflow-hidden">
                <div className="flex items-center justify-between px-3 py-1.5 border-b border-slate-800/80 bg-slate-900/50">
                  <span className="text-[11px] font-semibold text-slate-400">命令预览（与 golden 逐字节同源）</span>
                  <button
                    onClick={() => void copy(preview.cmd)}
                    className="flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
                  >
                    <Copy size={12} /> 复制
                  </button>
                </div>
                <pre className="px-3 py-2.5 font-mono text-[11.5px] leading-relaxed text-slate-300 whitespace-pre-wrap break-all">
                  {preview.pretty}
                </pre>
              </div>
            </div>
          )}

          {/* 已终态的 job：回看快照 */}
          {jobId && !running && stream.finished && (
            <div className="space-y-3">
              <ProgressCard progress={stream.progress} state={stream.state ?? jobState} />
              <LogPanel text={stream.log} />
              <button
                onClick={() => { setJobId(null); setJobState(null) }}
                className="text-[12px] text-slate-400 hover:text-slate-200"
              >
                ← 返回表单
              </button>
            </div>
          )}
        </>
      )}

      <ConfirmModal
        open={confirmOpen}
        title="GPU 当前被占用"
        body="显存利用率已很高，继续可能与别的进程抢显存（可能 OOM）。确认继续？"
        confirmLabel="继续量化"
        onConfirm={() => {
          setConfirmOpen(false)
          setBusy(true)
          void (async () => {
            try {
              const r = await api.quantize(toParams())
              setJobId(r.job_id)
              setJobState(r.job.state)
            } catch (e) {
              toast.show(e instanceof Error ? e.message : String(e), 'error')
            } finally {
              setBusy(false)
            }
          })()
        }}
        onCancel={() => setConfirmOpen(false)}
      />
    </div>
  )
}

const inputCls =
  'w-full px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-[13px] text-slate-100 outline-none focus:border-violet-500/60 placeholder:text-slate-600'

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
      <h3 className="text-[12px] font-semibold text-slate-400 tracking-wide uppercase">{title}</h3>
      {children}
    </section>
  )
}

function Field({ label, full, children }: { label: string; full?: boolean; children: React.ReactNode }) {
  return (
    <label className={`block space-y-1 ${full ? 'col-span-2' : ''}`}>
      <span className="text-[12px] text-slate-400">{label}</span>
      {children}
    </label>
  )
}

function Toggle({
  label, checked, onChange,
}: {
  label: string
  checked: boolean
  onChange: (v: boolean) => void
}) {
  return (
    <label className="flex items-center gap-2 pt-5 cursor-pointer">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="accent-violet-500"
      />
      <span className="text-[13px] text-slate-300 font-mono">{label}</span>
    </label>
  )
}
