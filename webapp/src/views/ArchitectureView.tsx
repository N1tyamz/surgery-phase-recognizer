import { useState } from 'react'
import { motion } from 'motion/react'
import { ArrowRight, Download, Save, Check } from 'lucide-react'
import type { ProjectConfig } from '../data/constants'
import { GlassSwitch, SegmentedGlassControl } from '../components/AffectUI'

interface ArchitectureViewProps {
  config: ProjectConfig
  backendOnline: boolean
  onSaveConfig: (next: ProjectConfig) => Promise<void>
}

type NodeKey = 'input' | 'backbone' | 'tool_head' | 'concat' | 'phase_head' | 'temporal'

export function ArchitectureView({ config, backendOnline, onSaveConfig }: ArchitectureViewProps) {
  const [selected, setSelected] = useState<NodeKey>('concat')
  const [saving, setSaving] = useState(false)
  const [savedFlag, setSavedFlag] = useState(false)

  const featDim = config.model.backbone === 'alexnet' ? 4096 : 2048
  const concatMode = config.model.phase_concat
  const totalIn = featDim + config.model.num_tools

  const nodes: { key: NodeKey; title: string; shape: string; tag: string; detail: string; code: string }[] = [
    {
      key: 'input',
      title: 'Frame Batch',
      shape: `(B, 3, ${config.dataset.image_size}, ${config.dataset.image_size})`,
      tag: '1 fps · RGB',
      detail: 'Sampled from Cholec80 videos and normalized with ImageNet mean/std. Training applies random horizontal flip, color jitter, and mild ±5° rotation.',
      code: 'src/dataset.py → Cholec80Dataset',
    },
    {
      key: 'backbone',
      title: config.model.backbone === 'alexnet' ? 'AlexNet Backbone' : 'ResNet50 Backbone',
      shape: `(B, ${featDim})`,
      tag: config.model.pretrained ? 'ImageNet Pretrained' : 'Scratch',
      detail:
        config.model.backbone === 'alexnet'
          ? 'Original EndoNet feature extractor using AlexNet conv features + adaptive avgpool + FC6/FC7 producing a shared 4096-dim descriptor f.'
          : 'Modern upgrade replacing AlexNet with ResNet50 global pooled features producing a richer, lower-variance 2048-dim descriptor f.',
      code: 'src/model.py → EndoNet.extract_features()',
    },
    {
      key: 'tool_head',
      title: 'Tool Head',
      shape: `(B, ${config.model.num_tools})`,
      tag: 'BCEWithLogitsLoss',
      detail: 'Linear projection from shared features (with dropout) to 7 binary instrument presence logits: Grasper, Bipolar, Hook, Scissors, Clipper, Irrigator, SpecimenBag.',
      code: `self.tool_head = nn.Linear(${featDim}, ${config.model.num_tools})`,
    },
    {
      key: 'concat',
      title: 'Feature Fusion',
      shape: `(B, ${totalIn})`,
      tag: concatMode === 'sigmoid' ? '[f, σ(tool_logits)]' : '[f, tool_logits]',
      detail:
        'Core EndoNet inductive bias: predicted instrument presence is concatenated onto the visual representation so the Phase Head directly reasons about which tools are active.',
      code:
        concatMode === 'sigmoid'
          ? 'combined = torch.cat([feat, torch.sigmoid(tool_logits)], dim=1)'
          : 'combined = torch.cat([feat, tool_logits], dim=1)',
    },
    {
      key: 'phase_head',
      title: 'Phase Head',
      shape: `(B, ${config.model.num_phases})`,
      tag: 'CrossEntropyLoss',
      detail: 'Predicts frame-level logits over the 7 surgical phases. Supports class weighting and label smoothing to handle rare phases like GallbladderPackaging.',
      code: `self.phase_head = nn.Linear(${totalIn}, ${config.model.num_phases})`,
    },
    {
      key: 'temporal',
      title: config.temporal.type === 'bilstm' ? 'BiLSTM + HMM' : 'LSTM + HMM',
      shape: `(B, T, ${config.model.num_phases})`,
      tag: 'Stage 2 Optional',
      detail: 'Processes full variable-length video feature sequences with LayerNorm + packed LSTM/BiLSTM (and/or pure-NumPy log-space Viterbi HMM) to eliminate single-frame flicker.',
      code: 'src/model.py → TemporalBiLSTM  |  src/temporal.py → PhaseHMM',
    },
  ]

  const activeNode = nodes.find((n) => n.key === selected) ?? nodes[0]

  const updateModel = (patch: Partial<ProjectConfig['model']>) => {
    void onSaveConfig({ ...config, model: { ...config.model, ...patch } })
  }

  const updateTemporal = (patch: Partial<ProjectConfig['temporal']>) => {
    void onSaveConfig({ ...config, temporal: { ...config.temporal, ...patch } })
  }

  const handleExplicitSave = async () => {
    setSaving(true)
    try {
      await onSaveConfig(config)
      setSavedFlag(true)
      setTimeout(() => setSavedFlag(false), 1600)
    } finally {
      setSaving(false)
    }
  }

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(config, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'endonet_config.json'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <motion.div
      className="stack"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.34, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="page-header">
        <div>
          <h1 className="page-title">EndoNet Architecture & Config</h1>
          <p className="page-subtitle">
            Inspect tensor dimensions across the shared CNN trunk, tool-to-phase concatenation, and Stage 2 temporal smoothing heads.
          </p>
        </div>
        <div className="row-gap">
          <button type="button" className="btn" onClick={handleDownloadJson}>
            <Download size={14} />
            Export JSON
          </button>
          <button type="button" className="btn btn--primary" onClick={handleExplicitSave} disabled={saving}>
            {savedFlag ? <Check size={14} /> : <Save size={14} />}
            {savedFlag ? 'Saved' : backendOnline ? 'Save config.yaml' : 'Apply Changes'}
          </button>
        </div>
      </div>

      {/* Interactive Flow Diagram */}
      <div className="glass-panel stack" style={{ gap: 16 }}>
        <div className="row-between">
          <div>
            <h2 className="section-title">Multi-Task Forward Pass</h2>
            <p className="section-desc">Click any block to inspect its tensor shape, loss, and PyTorch implementation.</p>
          </div>
          <div className="row-gap">
            <SegmentedGlassControl
              layoutId="arch-backbone"
              value={config.model.backbone}
              onChange={(v) => updateModel({ backbone: v })}
              options={[
                { value: 'resnet50', label: 'ResNet50 (2048)' },
                { value: 'alexnet', label: 'AlexNet (4096)' },
              ]}
            />
            <SegmentedGlassControl
              layoutId="arch-concat"
              value={config.model.phase_concat}
              onChange={(v) => updateModel({ phase_concat: v })}
              options={[
                { value: 'sigmoid', label: 'sigmoid(logits)' },
                { value: 'logits', label: 'raw logits' },
              ]}
            />
          </div>
        </div>

        <div className="arch-flow">
          {nodes.map((node, i) => (
            <div key={node.key} style={{ display: 'flex', alignItems: 'center', gap: 12, flex: 1, minWidth: 165 }}>
              <button
                type="button"
                className={`arch-node ${selected === node.key ? 'arch-node--selected' : ''}`}
                onClick={() => setSelected(node.key)}
                style={{ textAlign: 'left', color: 'inherit', width: '100%' }}
              >
                <span className="badge badge--accent" style={{ marginBottom: 8 }}>{node.tag}</span>
                <div style={{ fontWeight: 650, fontSize: '0.88rem' }}>{node.title}</div>
                <div className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                  {node.shape}
                </div>
              </button>
              {i < nodes.length - 1 && <ArrowRight size={16} className="arch-arrow" />}
            </div>
          ))}
        </div>

        <motion.div
          key={activeNode.key}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.2 }}
          className="glass-subtle"
        >
          <div className="row-between" style={{ marginBottom: 6 }}>
            <strong style={{ fontSize: '0.94rem' }}>{activeNode.title}</strong>
            <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--accent)' }}>{activeNode.shape}</span>
          </div>
          <p style={{ margin: '0 0 10px', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>{activeNode.detail}</p>
          <pre className="code-block">{activeNode.code}</pre>
        </motion.div>
      </div>

      {/* Hyperparameter Config Cards */}
      <div className="grid-2">
        <div className="glass-panel stack" style={{ gap: 14 }}>
          <h2 className="section-title">Stage 1 Backbone Settings</h2>
          <div className="grid-2">
            <div className="field">
              <label htmlFor="cfg-dropout">Dropout</label>
              <input
                id="cfg-dropout"
                className="input mono"
                type="number"
                step={0.05}
                min={0}
                max={0.8}
                value={config.model.dropout}
                onChange={(e) => updateModel({ dropout: Number(e.target.value) })}
              />
            </div>
            <div className="field">
              <label htmlFor="cfg-img">Image Size</label>
              <input
                id="cfg-img"
                className="input mono"
                type="number"
                step={32}
                min={128}
                max={512}
                value={config.dataset.image_size}
                onChange={(e) =>
                  void onSaveConfig({ ...config, dataset: { ...config.dataset, image_size: Number(e.target.value) } })
                }
              />
            </div>
          </div>
          <GlassSwitch
            id="cfg-pretrained"
            checked={config.model.pretrained}
            onChange={(v) => updateModel({ pretrained: v })}
            label="ImageNet Pretrained Weights"
            hint="Recommended for fast convergence on Cholec80"
          />
          <GlassSwitch
            id="cfg-classw"
            checked={config.training.use_class_weights}
            onChange={(v) =>
              void onSaveConfig({ ...config, training: { ...config.training, use_class_weights: v } })
            }
            label="Inverse-Frequency Phase Weights"
            hint="Boosts recall on shorter phases (Packaging, Retraction)"
          />
          <GlassSwitch
            id="cfg-posw"
            checked={config.training.use_pos_weight}
            onChange={(v) =>
              void onSaveConfig({ ...config, training: { ...config.training, use_pos_weight: v } })
            }
            label="Tool Positive-Class Weighting"
            hint="Balances sparse instruments like Scissors and Clipper"
          />
        </div>

        <div className="glass-panel stack" style={{ gap: 14 }}>
          <h2 className="section-title">Stage 2 Temporal Smoothing</h2>
          <div className="grid-2">
            <div className="field">
              <label htmlFor="cfg-rnn-type">RNN Type</label>
              <select
                id="cfg-rnn-type"
                className="select"
                value={config.temporal.type}
                onChange={(e) => updateTemporal({ type: e.target.value as 'bilstm' | 'lstm' })}
              >
                <option value="bilstm">BiLSTM (offline bidirectional)</option>
                <option value="lstm">LSTM (causal / streaming)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="cfg-hidden">Hidden Size</label>
              <input
                id="cfg-hidden"
                className="input mono"
                type="number"
                step={32}
                min={32}
                max={1024}
                value={config.temporal.hidden_size}
                onChange={(e) => updateTemporal({ hidden_size: Number(e.target.value) })}
              />
            </div>
            <div className="field">
              <label htmlFor="cfg-layers">Layers</label>
              <input
                id="cfg-layers"
                className="input mono"
                type="number"
                min={1}
                max={4}
                value={config.temporal.num_layers}
                onChange={(e) => updateTemporal({ num_layers: Number(e.target.value) })}
              />
            </div>
            <div className="field">
              <label htmlFor="cfg-hmm-alpha">HMM Laplace α</label>
              <input
                id="cfg-hmm-alpha"
                className="input mono"
                type="number"
                step={0.5}
                min={0.1}
                value={config.temporal.hmm_alpha}
                onChange={(e) => updateTemporal({ hmm_alpha: Number(e.target.value) })}
              />
            </div>
          </div>
          <GlassSwitch
            id="cfg-toolprobs"
            checked={config.temporal.use_tool_probs}
            onChange={(v) => updateTemporal({ use_tool_probs: v })}
            label="Feed Tool Probabilities to RNN"
            hint="Concatenates σ(tool_logits) with visual features before BiLSTM"
          />
          <GlassSwitch
            id="cfg-fwd"
            checked={config.temporal.hmm_enforce_forward}
            onChange={(v) => updateTemporal({ hmm_enforce_forward: v })}
            label="Enforce Forward Phase Transitions"
            hint="Downweights implausible backward jumps during Viterbi decoding"
          />
        </div>
      </div>
    </motion.div>
  )
}
