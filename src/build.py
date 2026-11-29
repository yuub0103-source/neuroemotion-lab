import re, pathlib
base = pathlib.Path('.')
html = (base/'index.html').read_text(encoding='utf-8')
css  = (base/'styles.css').read_text(encoding='utf-8')
data = (base/'data.js').read_text(encoding='utf-8')
app  = (base/'app.js').read_text(encoding='utf-8')

html = html.replace('<link rel="stylesheet" href="styles.css">', '<style>\n'+css+'\n</style>')
html = html.replace('<script src="data.js"></script>', '<script>\n'+data+'\n</script>')
html = html.replace('<script src="app.js"></script>', '<script>\n'+app+'\n</script>')

# sanity: no remaining sibling refs
assert 'styles.css' not in html.split('<style>')[0]
assert 'src="data.js"' not in html and 'src="app.js"' not in html
pathlib.Path('dist').mkdir(exist_ok=True)
(base/'dist'/'index.html').write_text(html, encoding='utf-8')
print('OK bytes=', len(html.encode('utf-8')))
