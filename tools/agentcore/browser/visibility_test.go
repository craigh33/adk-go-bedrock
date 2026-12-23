package browser

import (
	"context"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestExtractTextVisibilityInChrome(t *testing.T) {
	t.Parallel()
	chrome := os.Getenv("CHROME_BIN")
	if chrome == "" {
		t.Skip("set CHROME_BIN to a Chrome or Chromium executable")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	html := `<!doctype html><body>
<article style="display:contents"><p>Visible data</p></article>
<main>Public <span style="opacity:0">Invisible</span> text</main>
<aside><span>Alpha </span><span style="opacity:0">Invisible</span><span> Beta</span></aside>
<h2 style="text-transform:uppercase">account<span style="opacity:0">#</span></h2>
<div id="restored" style="visibility:hidden">Hidden<span style="visibility:visible">Restored</span></div>
<div style="opacity:0"><span id="hidden">Hidden</span></div>
<section>Hello <b>world</b><br>Next line<span style="opacity:0">Hidden</span><pre>  indented</pre></section>
<script>
const read = ` + visibleTextExpression + `;
const selectors = ["article", "main", "aside", "h2", "#restored", "#hidden", "section"];
document.body.textContent = JSON.stringify(selectors.map(selector => read(document.querySelector(selector))));
</script>`
	path := filepath.Join(t.TempDir(), "visibility.html")
	if err := os.WriteFile(path, []byte(html), 0o600); err != nil {
		t.Fatal(err)
	}
	fixture := url.URL{Scheme: "file", Path: "/" + strings.TrimPrefix(filepath.ToSlash(path), "/")}
	cmd := exec.CommandContext(ctx, chrome, "--headless", "--disable-background-networking",
		"--no-first-run", "--user-data-dir="+t.TempDir(), "--dump-dom", fixture.String())
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("Chrome: %v\n%s", err, out)
	}
	const want = `["Visible data","Public text","Alpha Beta","ACCOUNT","Restored","","Hello world\nNext line\n  indented"]`
	if !strings.Contains(string(out), want) {
		t.Errorf("expected %s in Chrome output, got %s", want, out)
	}
}
