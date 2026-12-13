//go:build windows

package main

import "syscall"

var (
	kernel32                 = syscall.NewLazyDLL("kernel32.dll")
	procGetCurrentProcess    = kernel32.NewProc("GetCurrentProcess")
	procSetProcessWorkingSet = kernel32.NewProc("SetProcessWorkingSetSize")
)

func trimWorkingSet() {
	h, _, _ := procGetCurrentProcess.Call()
	if h != 0 {
		all := ^uintptr(0)
		_, _, _ = procSetProcessWorkingSet.Call(h, all, all)
	}
}
