// Token exchange for saving a camera recording (and its predictions file) straight from the browser to
// Vercel Blob (recordings are too big to pass through a function).
// Only a device that holds the upload key (unlocked from the admin panel) may upload.
import { handleUpload } from '@vercel/blob/client';
import { configured, isUploadKey, json, notConfigured, safePath } from '../lib/auth.js';

export async function POST(request) {
  if (!configured()) return notConfigured();
  let body;
  try { body = await request.json(); } catch { return json({ error: 'Bad request.' }, 400); }
  try {
    const result = await handleUpload({
      body,
      request,
      onBeforeGenerateToken: async (pathname, clientPayload) => {
        if (!isUploadKey(clientPayload)) throw new Error('This device is not allowed to save recordings.');
        if (!safePath(pathname)) throw new Error('Bad file name.');
        return {
          allowedContentTypes: ['video/webm', 'video/mp4', 'application/json'],
          maximumSizeInBytes: 500 * 1024 * 1024,
          addRandomSuffix: true,
        };
      },
      onUploadCompleted: async () => {},
    });
    return json(result);
  } catch (error) {
    return json({ error: error.message }, 400);
  }
}
