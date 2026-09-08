$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$diagrams = @(
  "architecture_diagram",
  "data_flow_diagram",
  "sequence_diagram"
)

foreach ($name in $diagrams) {
  Write-Host "Rendering $name.mmd ..."
  npx -y @mermaid-js/mermaid-cli -i "$name.mmd" -o "$name.png" -b white -s 4
  python -c "from PIL import Image; p=r'$name.png'; im=Image.open(p); im.save(p, dpi=(300,300)); print('DPI stamped:', p, im.size)"
}

Write-Host "Done. PNGs written under $Root"
