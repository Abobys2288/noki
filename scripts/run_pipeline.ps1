param(
    [string]$Raw = "data/out/dialogs_raw.jsonl",
    [string]$Data = "data/out/dialogs_clean.jsonl",
    [string]$Tokenizer = "tokenizer/out/bpe.model.json",
    [string]$Config = "configs/noki_26m.json",
    [string]$Out = "train/out",
    [string]$Bin = "export/out/noki-26m.bin",
    [int]$Target = 30000,
    [switch]$SkipData,
    [switch]$SkipTokenize,
    [switch]$SkipTrain,
    [switch]$SkipExport
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not $SkipData) {
    python data/gen_dataset.py --target $Target --out $Raw
    python data/validate_dataset.py --input $Raw --output $Data --report data/out/dataset_report.json
}

if (-not $SkipTokenize) {
    python tokenizer/train_bpe.py --input $Data --output-dir tokenizer/out
}

if (-not $SkipTrain) {
    python train/train.py --config $Config --data $Data --tokenizer $Tokenizer --out $Out
}

if (-not $SkipExport) {
    python export/export_bin.py --checkpoint "$Out/best.pt" --tokenizer $Tokenizer --out $Bin
    python export/validate_quant.py --checkpoint "$Out/best.pt" --bin $Bin --data $Data --tokenizer $Tokenizer
    python export/inspect_bin.py --bin $Bin
}
