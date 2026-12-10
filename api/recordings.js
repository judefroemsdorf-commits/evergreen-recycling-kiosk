// Admin only.  GET -> list of saved recordings.  DELETE ?pathname=... -> remove one.
import { del, list } from '@vercel/blob';
import { PREFIX, configured, isAdmin, json, notConfigured, safePath } from '../lib/auth.js';

export async function GET(request) {
  if (!configured()) return notConfigured();
  if (!isAdmin(request)) return json({ error: 'Not signed in.' }, 401);
  const recordings = [];
  let cursor;
  do {
    const page = await list({ prefix: PREFIX, cursor, limit: 1000 });
    for (const b of page.blobs) recordings.push({ pathname: b.pathname, size: b.size, uploadedAt: b.uploadedAt });
    cursor = page.hasMore ? page.cursor : undefined;
  } while (cursor);
  recordings.sort((a, b) => new Date(b.uploadedAt) - new Date(a.uploadedAt));
  return json({ recordings });
}

export async function DELETE(request) {
  if (!configured()) return notConfigured();
  if (!isAdmin(request)) return json({ error: 'Not signed in.' }, 401);
  const pathname = new URL(request.url).searchParams.get('pathname');
  if (!safePath(pathname)) return json({ error: 'Bad file name.' }, 400);
  const page = await list({ prefix: pathname, limit: 5 });
  const blob = page.blobs.find((b) => b.pathname === pathname);
  if (!blob) return json({ error: 'Not found.' }, 404);
  await del(blob.url);
  return json({ deleted: pathname });
}
