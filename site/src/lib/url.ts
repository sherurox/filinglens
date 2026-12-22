/** A site path under the configured base: href("/companies/aapl/") -> "/filinglens/companies/aapl/". */
export function href(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, "");
  return base + (path.startsWith("/") ? path : `/${path}`);
}
