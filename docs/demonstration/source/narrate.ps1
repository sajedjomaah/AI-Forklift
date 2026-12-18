param([string]$Work)
$ErrorActionPreference='Stop'
$root = Join-Path $Work 'voice'
New-Item -ItemType Directory -Path $root -Force | Out-Null
$voice=New-Object -ComObject SAPI.SpVoice
$t=$voice.GetVoices() | Where-Object {$_.GetDescription() -like '*Zira*'} | Select-Object -First 1
if (-not $t) {throw 'English Zira voice unavailable'}
$voice.Voice=$t
$voice.Rate=-1
$voice.Volume=100
$cues=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'cues.json') -Raw -Encoding UTF8 | ConvertFrom-Json
for ($i=0; $i -lt $cues.Count; $i++) {
 $f=New-Object -ComObject SAPI.SpFileStream
 $f.Format.Type=22
 $f.Open((Join-Path $root ("{0:00}.wav" -f $i)),3)
 $voice.AudioOutputStream=$f
 [void]$voice.Speak([string]$cues[$i][1])
 $f.Close()
}
$voice.Voice.GetDescription() | Set-Content -LiteralPath (Join-Path $root 'voice.txt') -Encoding UTF8

