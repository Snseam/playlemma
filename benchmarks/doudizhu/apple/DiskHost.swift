import Foundation
import Virtualization

final class Delegate: NSObject, VZVirtualMachineDelegate {
    func guestDidStop(_ vm: VZVirtualMachine) { exit(0) }
    func virtualMachine(_ vm: VZVirtualMachine, didStopWithError err: Error) {
        fputs("guest \(err)\n",stderr)
        exit(1)
    }
}
alarm(650)
let cfg = VZVirtualMachineConfiguration()
cfg.cpuCount = 1
cfg.memorySize = 512 * 1024 * 1024
let loader = VZLinuxBootLoader(kernelURL: URL(fileURLWithPath: CommandLine.arguments[1]))
loader.commandLine = "console=hvc0 root=/dev/vda rootfstype=ext4 rootwait ro init=/bin/busybox panic=1 loglevel=5 -- sh /init"
cfg.bootLoader = loader
let port = VZVirtioConsoleDeviceSerialPortConfiguration()
port.attachment = VZFileHandleSerialPortAttachment(fileHandleForReading: .standardInput, fileHandleForWriting: .standardOutput)
cfg.serialPorts=[port]
cfg.entropyDevices=[VZVirtioEntropyDeviceConfiguration()]
guard VZLinuxRosettaDirectoryShare.availability == .installed else {
    fatalError("Missing existing Rosetta support")
}
let tag = VZVirtioFileSystemDeviceConfiguration(tag: "rosetta")
tag.share = try VZLinuxRosettaDirectoryShare()
cfg.directorySharingDevices = [tag]
let disk = try VZDiskImageStorageDeviceAttachment(url: URL(fileURLWithPath: CommandLine.arguments[2]), readOnly: true)
cfg.storageDevices = [VZVirtioBlockDeviceConfiguration(attachment: disk)]
try cfg.validate()
let guest = VZVirtualMachine(configuration:cfg)
let delegate = Delegate()
guest.delegate = delegate
guest.start { r in
    if case .failure(let err) = r { fputs("start \(err)\n",stderr); exit(1) }
}
dispatchMain()
