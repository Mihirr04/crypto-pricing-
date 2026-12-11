# Run once from an elevated PowerShell (Run as administrator).
# Switches the collector and backfill tasks from "run only when user is logged on" (Interactive)
# to "run whether user is logged on or not" with no stored password (S4U), so they keep running
# after a Windows Update restart that lands on the logon screen. S4U tasks have no network
# credentials for domain shares; they do have internet access and reach the local PostgreSQL
# with the password in .env, which is all these tasks need. CollectorHealth stays Interactive
# because its toast notifications need the user's desktop session.
$ErrorActionPreference = 'Stop'
$user = "$env:USERDOMAIN\$env:USERNAME"
$p = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
foreach ($name in 'DeribitCollector', 'DailyBackfill') {
    Set-ScheduledTask -TaskPath '\CryptoPricing\' -TaskName $name -Principal $p | Out-Null
    $t = Get-ScheduledTask -TaskPath '\CryptoPricing\' -TaskName $name
    "{0}: LogonType={1}" -f $name, $t.Principal.LogonType
}
