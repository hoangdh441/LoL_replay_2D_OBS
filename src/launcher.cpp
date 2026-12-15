#include <windows.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path getExecutableDir() {
    std::wstring buf(MAX_PATH, L'\0');
    while (true) {
        DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0) {
            return fs::current_path();
        }
        if (len < buf.size()) {
            buf.resize(len);
            return fs::path(buf).parent_path();
        }
        buf.resize(buf.size() * 2);
    }
}

fs::path findProjectRoot(const fs::path& exeDir) {
    const std::vector<fs::path> candidates = {
        exeDir,
        exeDir / L"LoL_replay_2D-main",
        fs::current_path(),
        fs::current_path() / L"LoL_replay_2D-main",
    };

    for (const auto& dir : candidates) {
        std::error_code ec;
        if (fs::exists(dir / L"tools" / L"app_server.py", ec)) {
            return fs::weakly_canonical(dir, ec);
        }
    }
    return {};
}

int runCommandW(const std::wstring& cmdLine, bool silent = false) {
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    DWORD flags = 0;

    HANDLE hNull = INVALID_HANDLE_VALUE;
    if (silent) {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        hNull = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
        if (hNull != INVALID_HANDLE_VALUE) {
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
            si.hStdOutput = hNull;
            si.hStdError = hNull;
        }
        flags |= CREATE_NO_WINDOW;
    }

    std::wstring mutableCmd = cmdLine;
    BOOL ok = CreateProcessW(
        nullptr,
        mutableCmd.data(),
        nullptr,
        nullptr,
        TRUE,
        flags,
        nullptr,
        nullptr,
        &si,
        &pi);

    if (hNull != INVALID_HANDLE_VALUE) {
        CloseHandle(hNull);
    }
    if (!ok) {
        return -1;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 1;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return static_cast<int>(exitCode);
}

bool testPythonCommand(const std::wstring& pythonCmd) {
    const std::wstring testCmd =
        pythonCmd + L" -c \"import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)\"";
    return runCommandW(testCmd, true) == 0;
}

std::wstring findPythonCommand() {
    std::vector<std::wstring> candidates;

    wchar_t foundPath[MAX_PATH]{};
    if (SearchPathW(nullptr, L"python.exe", nullptr, MAX_PATH, foundPath, nullptr) > 0) {
        std::wstring pathStr(foundPath);
        if (pathStr.find(L"WindowsApps") == std::wstring::npos) {
            candidates.push_back(L"\"" + pathStr + L"\"");
        }
    }

    candidates.push_back(L"py -3");
    candidates.push_back(L"\"C:\\msys64\\mingw64\\bin\\python.exe\"");
    candidates.push_back(L"\"C:\\msys64\\ucrt64\\bin\\python.exe\"");
    candidates.push_back(L"\"C:\\msys64\\clang64\\bin\\python.exe\"");
    candidates.push_back(L"python");
    candidates.push_back(L"python3");

    for (const auto& cand : candidates) {
        if (testPythonCommand(cand)) {
            return cand;
        }
    }
    return L"";
}

void pauseBeforeExit() {
    std::cout << "\nNhan Enter de dong cua so...";
    std::cin.get();
}

}  // namespace

int main() {
    SetConsoleOutputCP(CP_UTF8);
    std::cout << "Khoi dong LoL_Replay_2D...\n";

    const fs::path exeDir = getExecutableDir();
    const fs::path projectRoot = findProjectRoot(exeDir);
    if (projectRoot.empty()) {
        std::cerr << "[Loi] Khong tim thay tools/app_server.py.\n"
                  << "Hay dat LoL_Replay_2D.exe trong thu muc LoL_replay_2D-main hoac thu muc chua no.\n";
        pauseBeforeExit();
        return 1;
    }

    SetCurrentDirectoryW(projectRoot.c_str());

    std::error_code ec;
    if (!fs::exists(projectRoot / L"timeline_processor.exe", ec)) {
        std::cerr << "[Canh bao] Khong tim thay timeline_processor.exe trong: "
                  << projectRoot.string() << "\n"
                  << "Tinh nang noi suy 1 FPS se can timeline_processor.exe.\n";
    }

    const std::wstring pythonCmd = findPythonCommand();
    if (pythonCmd.empty()) {
        std::cerr << "[Loi] Khong tim thay Python 3.10+ tren may.\n"
                  << "Vui long cai Python 3.10+ (hoac MSYS2 python) va thu lai.\n";
        pauseBeforeExit();
        return 1;
    }

    const std::wstring launchCmd = pythonCmd + L" tools\\app_server.py";
    const int code = runCommandW(launchCmd);
    if (code != 0) {
        std::cerr << "\n[Loi] Ung dung thoat voi ma loi: " << code << ".\n";
        pauseBeforeExit();
    }
    return code;
}
