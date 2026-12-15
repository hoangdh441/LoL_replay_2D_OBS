#include <cstdlib>
#include <iostream>

int main() {
    std::cout << "Khoi dong LoL_Replay_2D...\n";
    int code = std::system("python tools/app_server.py");
    if (code != 0) {
        std::cerr << "[Loi] Khong the khoi dong tools/app_server.py (ma loi: " << code << ").\n";
        std::cerr << "Hay dam bao da cai Python va chay tu thu muc goc LoL_replay_2D.\n";
    }
    return code;
}
