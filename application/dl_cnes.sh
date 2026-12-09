#!/bin/zsh
# Tai CNES ST, LT, PF cho tham quyen 12/2018, 12/2019, 12/2022, 12/2023
cd "$(dirname $0)/cnes"
UFS=(AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO)
for g in ST LT PF; do for uf in $UFS; do for ym in 1812 1912 2212 2312; do echo $g/$g$uf$ym.dbc; done; done; done |
 xargs -P 4 -I{} sh -c 'f=$(basename {}); [ -s $f ] || for t in 1 2 3; do curl -s -m 900 -o $f.part ftp://ftp.datasus.gov.br/dissemin/publicos/CNES/200508_/Dados/{} && mv $f.part $f && break; sleep 5; done'
echo DONE; ls *.dbc | wc -l
