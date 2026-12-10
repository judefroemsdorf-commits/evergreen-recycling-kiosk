// Admin only.  GET ?pathname=recordings/... -> the video file, as a download.
import { get } from '@vercel/blob';
import { configured, isAdmin, json, notConfigured, safePath } from '../lib/auth.js';

export async function GET(request) {
  if (!configured()) return notConfigured();
  if (!isAdmin(request)) return json({ error: 'Not signed in.' }, 401);
  const pathname = new URL(request.url).searchParams.get('pathname');
  if (!safePath(pathname)) return json({ error: 'Bad file name.' }, 400);
  const result = await get(pathname, { access: 'private' });
  if (!result || result.statusCode !== 200) return json({ error: 'Not found.' }, 404);
  const name = pathname.split('/').pop().replace(/[^\w.\-]/g, '_');
  return new Response(result.stream, {
    headers: {
      'Content-Type': result.blob.contentType || 'application/octet-stream',
      'Content-Disposition': `attachment; filename="${name}"`,
      'X-Content-Type-Options': 'nosniff',
      'Cache-Control': 'private, no-store',
    },
  });
}
