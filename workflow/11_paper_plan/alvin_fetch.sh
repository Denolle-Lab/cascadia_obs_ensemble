#!/bin/bash
# D-B119 scoping (3) Alvin Canyon: public downloads, each into its own new directory under external_geo.
# Data are untrusted: no code is run from these directories; Python readers use -I.
# Provenance rows appended to $E/alvin_fetch_log.tsv (url, file, md5, local time).
set -u
E=/wd1/mdenolle_data/external_geo
LOG=$E/alvin_fetch_log.tsv
[ -f "$LOG" ] || printf "dataset\turl\tfile\tmd5\tbytes\tdownloaded_local\n" > "$LOG"
get() {  # get <dataset> <url> <outfile>
  local ds=$1 url=$2 out=$E/$1/$3
  mkdir -p "$E/$ds"
  curl -sS -L --fail --max-time 900 -A "python-requests/2.33" -o "$out" "$url" || { echo "FAIL $url"; return 1; }
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$ds" "$url" "$out" "$(md5sum "$out" | cut -d' ' -f1)" "$(stat -c %s "$out")" "$(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$LOG"
  echo "OK $out"
}
case "${1:-all}" in
  slab|all)
    get alvin_mccrory2012_ds633 https://pubs.usgs.gov/ds/633/DS633_Data.zip DS633_Data.zip ;;&
  emag|all)
    get alvin_emag2v3 "https://gis.ngdc.noaa.gov/arcgis/rest/services/EMAG2v3/ImageServer/exportImage?bbox=-126.5,43.0,-123.5,46.0&bboxSR=4326&imageSR=4326&size=90,90&format=tiff&pixelType=F32&interpolation=RSP_NearestNeighbor&f=image" emag2v3_sealevel_box.tif ;;&
  comcat|all)
    get alvin_comcat_central_or "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1970-01-01&endtime=2026-11-30&minlatitude=43.5&maxlatitude=45.5&minlongitude=-126.0&maxlongitude=-123.6&orderby=time-asc&limit=20000" comcat_43.5-45.5N_126-123.6W_1970-2026.csv
    get alvin_comcat_central_or "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=1970-01-01&endtime=2026-11-30&minlatitude=43.5&maxlatitude=45.5&minlongitude=-126.0&maxlongitude=-123.6&producttype=moment-tensor" comcat_mt_43.5-45.5N_126-123.6W.geojson
    get alvin_comcat_central_or "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=1970-01-01&endtime=2026-11-30&minlatitude=43.5&maxlatitude=45.5&minlongitude=-126.0&maxlongitude=-123.6&producttype=focal-mechanism" comcat_fm_43.5-45.5N_126-123.6W.geojson ;;
esac
case "${1:-all}" in
  grav|all)   # Sandwell et al. satellite free-air gravity V33.1 (topex form serves V33.1), 1-arcmin XYZ
    ds=alvin_sandwell_grav_v33.1; mkdir -p $E/$ds; out=$E/$ds/grav_v33.1_43-46N_126.5-123.5W.xyz
    curl -sS -m 300 -A "python-requests/2.33" --form-string north=46 --form-string south=43 --form-string west=-126.5 \
      --form-string east=-123.5 --form-string mag=0.1 https://topex.ucsd.edu/cgi-bin/get_data.cgi -o $out
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" $ds "https://topex.ucsd.edu/cgi-bin/get_data.cgi (POST north=46 south=43 west=-126.5 east=-123.5 mag=0.1)" $out "$(md5sum $out|cut -d' ' -f1)" "$(stat -c %s $out)" "$(date '+%Y-%m-%d %H:%M:%S %Z')" >> $LOG ;;&
  supp|all)   # GSA Data Repository supplements (figshare, CC BY-NC 4.0)
    get alvin_morton2018_gsa2018361 https://ndownloader.figshare.com/files/23313224 2018361.pdf
    get alvin_trehu2008_gsa2008032 https://ndownloader.figshare.com/files/22758176 2008032.pdf
    get alvin_trehu2012_gsa2012042 https://ndownloader.figshare.com/files/23293301 2012042.pdf ;;
esac
case "${1:-all}" in
  trehu23|all)  # Trehu et al. 2023 ESSS 3:10085, CC BY 4.0 (NSF PAR accepted copy)
    get alvin_trehu2023_esss https://par.nsf.gov/servlets/purl/10495074 trehu2023_esss_10085.pdf ;;
esac
