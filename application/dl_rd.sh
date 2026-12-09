#!/bin/zsh
# Tai SIH/SUS RD tu FTP DATASUS: tham quyen 2018-01..2020-03 va 2022-01..2024-03 (6 luong song song)
cd "$(dirname $0)/raw"
UFS=(AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO)
for uf in $UFS; do
  for y in 18 19 22 23; do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do echo RD${uf}${y}${m}.dbc; done; done
  for x in 2001 2002 2003 2401 2402 2403; do echo RD${uf}${x}.dbc; done
done | xargs -P 6 -I{} sh -c '[ -s {} ] || for t in 1 2 3; do curl -s -m 600 -o {}.part ftp://ftp.datasus.gov.br/dissemin/publicos/SIHSUS/200801_/Dados/{} && mv {}.part {} && break; sleep 5; done'
echo DONE; ls *.dbc | wc -l
