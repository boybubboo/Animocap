import type { GpuCapabilities } from '../types/mocap';

let cachedCapabilities: GpuCapabilities | null = null;

export function detectWebGlCapabilities(): GpuCapabilities {
  if (cachedCapabilities) {
    return cachedCapabilities;
  }

  let rendererName = 'Unknown GPU';
  let vendor = 'Unknown';
  let maxTextureSize = 4096;
  let isSoftwareGl = true;

  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (gl) {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      if (ext) {
        rendererName = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || 'WebGL2 GPU');
        vendor = String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) || 'Unknown');
      } else {
        rendererName = String(gl.getParameter(gl.RENDERER) || 'WebGL2 GPU');
        vendor = String(gl.getParameter(gl.VENDOR) || 'Unknown');
      }
      maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
      isSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(rendererName);
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    isSoftwareGl = true;
  }

  const isNvidia = /nvidia|geforce|rtx|gtx|quadro|tesla|ada/i.test(`${rendererName} ${vendor}`);
  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

  cachedCapabilities = {
    rendererName: cleanGpuLabel(rendererName),
    vendor,
    isNvidia,
    isSoftwareGl,
    hasWebGpu,
    webGpuAdapterName: null,
    maxTextureSize,
  };

  return cachedCapabilities;
}

export async function probeWebGpuAdapter(): Promise<GpuCapabilities> {
  const base = detectWebGlCapabilities();
  if (!base.hasWebGpu) return base;

  try {
    const gpuNav = navigator as unknown as {
      gpu?: {
        requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
          info?: { description?: string; vendor?: string; architecture?: string };
        } | null>;
      };
    };

    const adapter = await gpuNav.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (adapter) {
      const info = adapter.info ?? null;
      const adapterLabel = info?.description || info?.architecture || info?.vendor || null;
      if (adapterLabel) {
        const cleaned = cleanGpuLabel(adapterLabel);
        const isNvidia = base.isNvidia || /nvidia|geforce|rtx|gtx|quadro/i.test(cleaned);
        cachedCapabilities = {
          ...base,
          isNvidia,
          webGpuAdapterName: cleaned,
          rendererName: base.rendererName === 'Unknown GPU' ? cleaned : base.rendererName,
        };
        return cachedCapabilities;
      }
    }
  } catch {
    // WebGPU probe unavailable in sandboxed iframe
  }

  return base;
}

function cleanGpuLabel(raw: string): string {
  // Strip Chrome ANGLE wrapper: "ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Laptop GPU Direct3D11...)"
  const angleMatch = raw.match(/ANGLE\s*\(([^,]+),\s*([^,)]+)/i);
  if (angleMatch && angleMatch[2]) {
    return angleMatch[2]
      .replace(/Direct3D\d+.*/i, '')
      .replace(/vs_\d+_\d+.*/i, '')
      .replace(/\(0x[0-9a-f]+\)/gi, '')
      .trim();
  }
  return raw.replace(/\(0x[0-9a-f]+\)/gi, '').trim();
}
