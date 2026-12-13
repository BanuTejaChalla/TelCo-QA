# TelCo-QA complete Windows setup. Place in repository root.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Run($Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Exe $Arguments" }
}
function Get-Model($Url, $Path, $Hash) {
    if (!(Test-Path $Path)) {
        Run 'curl.exe' @('-fLsS','--retry','2',$Url,'-o',"$Path.part")
        Move-Item "$Path.part" $Path -Force
    }
    if ((Get-FileHash $Path -Algorithm SHA256).Hash -ne $Hash) { throw "Model checksum mismatch: $Path" }
}
if (!(Test-Path 'main.py') -or !(Test-Path 'dashboard.py')) { throw 'Place setup.ps1 in the TelCo-QA repository root.' }
Run 'py' @('-3.14','--version')
Run 'py' @('-3.12','--version')
if (!(Test-Path '.venv/Scripts/python.exe')) { Run 'py' @('-3.14','-m','venv','.venv') }
$core = '.\.venv\Scripts\python.exe'
Run $core @('-m','pip','install','-r','requirements.txt','-r','requirements-dashboard.txt','cleanlab','joblib','sentence-transformers','ipykernel','jupyter','thx01==1.0.0','torch==2.15.0','transformers==5.23.0','huggingface-hub==2.4.0','safetensors==0.8.0')
New-Item -ItemType Directory -Force 'data/external/indiclid-v1','data/external/xlit-pilot' | Out-Null
if (!(Test-Path 'data/external/indic-venv/Scripts/python.exe')) { Run 'py' @('-3.12','-m','venv','data/external/indic-venv') }
$indic = '.\data\external\indic-venv\Scripts\python.exe'
Run $indic @('-m','pip','install','--only-binary',':all:','fasttext-wheel==0.9.2','numpy==1.26.4','setuptools==81.0.0','jedi==0.20.2','pandas==2.2.3','openpyxl==3.1.5','tqdm==4.70.1','regex==2026.12.10','pytest==9.2.0')
$root = 'data/external/indiclid-v1'
Get-Model 'https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftn.zip' "$root/indiclid-ftn.zip" 'ECECF5889F8098F69153C0B6E36FC44CBDF679DC601EA469CCE2CE2E843452E7'
Get-Model 'https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-ftr.zip' "$root/indiclid-ftr.zip" '683B3083616F609DA905E9A2DB4E32244A9B960C537215C4DFB68B757191B248'
foreach ($kind in 'ftn','ftr') { Expand-Archive -LiteralPath "$root/indiclid-$kind.zip" -DestinationPath "$root/$kind" -Force }
if (!(Test-Path 'data/external/xlit-pilot/env/Scripts/python.exe')) { Run 'py' @('-3.12','-m','venv','data/external/xlit-pilot/env') }
$xlit = '.\data\external\xlit-pilot\env\Scripts\python.exe'
Run $xlit @('-m','pip','install','torch==2.8.0','--index-url','https://download.pytorch.org/whl/cpu')
Run $xlit @('-m','pip','install','numpy==2.2.6','psutil==7.0.0')
Get-Model 'https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip' 'data/external/xlit-pilot/indicxlit-en-indic-v1.0.zip' '31dabc448c14dfac03015763d35cc4c895d8ee2b831fe23c64a5c5aea4f169ca'
Run $core @('-c',"from huggingface_hub import snapshot_download; print(snapshot_download('LatentAILabs/yama-indic', revision='9e9174fc43f93cb01a05989d9f0f0c8465b1ee91'))")
foreach ($exe in $core,$indic,$xlit) { Run $exe @('-m','pip','check') }
Write-Host 'Setup finished. Launch: .\.venv\Scripts\python.exe -m streamlit run dashboard.py'
