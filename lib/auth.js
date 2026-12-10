// Shared sign-in helpers for the admin panel and the recording uploads.
//
// There is one secret: the ADMIN_PASSWORD environment variable set in Vercel.
// Signing in with it returns two derived keys (so the password itself is never
// stored in the browser):
//   - an admin token: lets the admin panel list, download and delete recordings
//   - an upload key:  lets one device (the kiosk) save its camera recordings
import { createHmac, timingSafeEqual } from 'node:crypto';

function derive(purpose) {
  const password = process.env.ADMIN_PASSWORD;
  if (!password) return null;
  return createHmac('sha256', password).update(`evergreen:${purpose}`).digest('hex');
}

function same(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string') return false;
  const x = Buffer.from(a), y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}

export const configured = () => Boolean(process.env.ADMIN_PASSWORD);
export const adminToken = () => derive('admin');
export const uploadKey = () => derive('upload');
export const passwordMatches = (given) => configured() && same(given, process.env.ADMIN_PASSWORD);
export const isUploadKey = (given) => configured() && same(given, uploadKey());

export function isAdmin(request) {
  const header = request.headers.get('authorization') || '';
  return configured() && same(header.replace(/^Bearer\s+/i, ''), adminToken());
}

export const json = (body, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
  });

export const notConfigured = () =>
  json({ error: 'The admin password has not been set. Add ADMIN_PASSWORD in the Vercel project settings and redeploy.' }, 503);

// Recordings live under this folder in the Blob store; nothing else is ever served or deleted.
export const PREFIX = 'recordings/';
export const safePath = (p) => typeof p === 'string' && p.startsWith(PREFIX) && !p.includes('..') && p.length < 300;
