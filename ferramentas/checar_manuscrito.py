# -*- coding: utf-8 -*-
"""
checar_manuscrito.py — conferências automáticas do checklist de submissão.

  1. rastros de versão (v5, v6, v7, "riscado", "pendência", "versão anterior");
  2. resumo com no máximo 250 palavras (PT, EN e ES);
  3. referências sem DOI (livros e anais podem ficar sem DOI; a lista é só um aviso);
  4. cada micro-bloco de código do manuscrito aparece, linha a linha e na mesma ordem,
     em algum dos scripts informados (equivale a conferir por diff);
  5. marcas [PENDENTE] que ainda faltam preencher.

Uso (PowerShell, na pasta do repositório):
  python ferramentas\\checar_manuscrito.py artigo\\quando_os_clusters_enganam.html auditoria_clusterizacao_psicometrica.py auditoria_extensoes.py
"""
import html
import re
import sys


def texto(t):
    t = re.sub(r'<svg.*?</svg>', ' ', t, flags=re.S)
    t = re.sub(r'<style.*?</style>', ' ', t, flags=re.S)
    return html.unescape(re.sub(r'<[^>]+>', ' ', t))


def linhas_norm(code):
    return [l.strip() for l in code.splitlines() if l.strip()]


def contido(bloco, script):
    b, s = linhas_norm(bloco), linhas_norm(script)
    if not b:
        return True
    for i in range(len(s) - len(b) + 1):
        if s[i:i + len(b)] == b:
            return True
    return False


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    h = open(sys.argv[1], encoding='utf-8').read()
    scripts = {p: open(p, encoding='utf-8').read() for p in sys.argv[2:]}
    falhas = 0
    tx = texto(h)

    pads = [r'\bv[4-9]\b', r'_v\d', r'riscad', r'\bpend[êe]nc', r'vers[ãa]o anterior', r'[Ee]sta vers[ãa]o']
    achados = [(p, m) for p in pads for m in re.findall(r'.{0,40}' + p + r'.{0,40}', tx)]
    print(f"1. Rastros de versão: {len(achados)}")
    for p, m in achados:
        print(f"   - [{p}] ...{m.strip()}...")
    falhas += bool(achados)

    print("2. Resumos:")
    for bid in ('resumo', 'abstract', 'resumen'):
        i = h.find(f'id="{bid}"')
        if i < 0:
            continue
        j = h.index('<div class="keywords">', i)
        seg = re.sub(r'<span class="pendente">.*?</span>', '', h[i:j])
        n = len(texto(seg).split()) - 1          # desconta o título
        ok = n <= 250
        falhas += not ok
        print(f"   - {bid}: {n} palavras {'OK' if ok else 'ACIMA DE 250'}")

    i = h.find('id="referencias"')
    refs = re.findall(r'<p>(.*?)</p>', h[i:h.index('</div>', i)], flags=re.S) if i >= 0 else []
    sem = [texto(r).strip()[:70] for r in refs if 'doi.org' not in r]
    print(f"3. Referências: {len(refs)} no total; {len(sem)} sem DOI (conferir se são livros/anais):")
    for r in sem:
        print(f"   - {r}")

    blocos = re.findall(r'<div class="ct-label">(.*?)</div>.*?<pre><code>(.*?)</code></pre>', h, flags=re.S)
    print(f"4. Micro-blocos: {len(blocos)}")
    for rot, code in blocos:
        code = html.unescape(re.sub(r'<[^>]+>', '', code))
        onde = [p for p, s in scripts.items() if contido(code, s)]
        ok = bool(onde)
        falhas += not ok
        print(f"   - {texto(rot).strip()[:60]}: {'idêntico em ' + ', '.join(onde) if ok else 'NÃO ENCONTRADO nos scripts informados'}")

    n_pend = h.count('[PENDENTE')
    print(f"5. Marcas [PENDENTE] restantes: {n_pend}")
    falhas += n_pend > 0
    print("\nTudo certo para submissão." if falhas == 0 else f"\n{falhas} item(ns) ainda pedem atenção.")


if __name__ == '__main__':
    main()
