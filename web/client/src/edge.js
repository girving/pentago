// Cloudflare worker in front of the lookup server (web/server)
//
// Runs only for /backend and /backend/<board>; everything else is a static file (wrangler.jsonc).

const origin = 'https://us-central1-naml-148801.cloudfunctions.net/pentago/'

export default {
  async fetch(request, env) {
    const {pathname} = new URL(request.url)
    const m = pathname.match(/^\/backend(?:\/(.*))?$/)
    if (!m)
      return env.ASSETS.fetch(request)
    if (request.method != 'GET' && request.method != 'HEAD')
      return new Response('method not allowed\n', {status: 405, headers: {allow: 'GET, HEAD'}})

    // Drop the query and the client's headers, so neither can be used to dodge the cache.  Cloudflare
    // doesn't cache json by default; cacheEverything makes it follow the server's cache-control, which
    // is a year for values and no-store for errors.
    return fetch(origin + (m[1] || ''), {method: request.method, cf: {cacheEverything: true}})
  }
}
