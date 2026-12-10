// POST { password } -> { token, uploadKey }
import { adminToken, configured, json, notConfigured, passwordMatches, uploadKey } from '../lib/auth.js';

export async function POST(request) {
  if (!configured()) return notConfigured();
  let body = {};
  try { body = await request.json(); } catch { /* empty body */ }
  if (!passwordMatches(body.password)) {
    await new Promise((r) => setTimeout(r, 800));   // slow down guessing
    return json({ error: 'Wrong password.' }, 401);
  }
  return json({ token: adminToken(), uploadKey: uploadKey() });
}
