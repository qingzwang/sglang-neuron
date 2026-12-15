systemctl stop pdh-p3-prefill 2>/dev/null; systemctl reset-failed pdh-p3-prefill 2>/dev/null
pkill -TERM -f 'disaggregation.balancer'; pkill -TERM -f 'sglang.launch_server'
for i in $(seq 30); do n=$(pgrep -fc 'sglang::|sglang.launch_server|disaggregation.balancer'); [ "$n" = 0 ] && break; sleep 2; done
n=$(pgrep -fc 'sglang::|sglang.launch_server|disaggregation.balancer'); if [ "$n" != 0 ]; then echo "force-killing $n"; pkill -9 -f 'sglang::'; pkill -9 -f 'sglang.launch_server'; pkill -9 -f 'disaggregation.balancer'; pkill -9 -f 'pd_gk.sh|pd_dfly.sh'; sleep 3; fi
echo "left: $(pgrep -fc 'sglang::|sglang.launch_server|disaggregation.balancer')"
