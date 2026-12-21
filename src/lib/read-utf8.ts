export async function readUtf8(file: File) {
  const bytes = await file.arrayBuffer();
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    throw new Error(`「${file.name}」无法按 UTF-8 读取，请转换编码后重试。`);
  }
}
