#include "TimelineProcessor.hpp"
#include "json.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <filesystem>

using json = nlohmann::json;

bool TimelineProcessor::loadFromJson(const std::string& jsonFilePath) {
    std::ifstream file(jsonFilePath);
    if (!file.is_open()) {
        std::cerr << "[Loi] Khong the mo file: " << jsonFilePath << "\n";
        return false;
    }

    json data;
    try {
        file >> data;
    } catch (const std::exception& e) {
        std::cerr << "[Loi] JSON khong hop le (" << jsonFilePath << "): " << e.what() << "\n";
        return false;
    }

    matchDuration = std::max(0, data.value("matchDuration", 0));

    // Reset dữ liệu cũ
    for (int i = 0; i < 10; ++i) {
        champions[i] = { i + 1, (i < 5 ? 100 : 200), "Unknown" };
        rawMovements[i].clear();
    }

    // Đọc thông tin 10 tướng
    if (data.contains("participants")) {
        for (const auto& p : data["participants"]) {
            int id = p.value("id", 0);
            if (id >= 1 && id <= 10) {
                champions[id - 1].team = p.value("team", (id <= 5 ? 100 : 200));
                champions[id - 1].champName = p.value("champion", "Unknown");
            }
        }
    }

    // Đọc danh sách tọa độ thô
    if (data.contains("movements")) {
        for (const auto& m : data["movements"]) {
            int id = m.value("id", 0);
            if (id >= 1 && id <= 10) {
                rawMovements[id - 1].push_back({
                    m.value("time", 0.0f),
                    m.value("x", 0.0f),
                    m.value("z", 0.0f)
                });
            }
        }
    }

    // Đảm bảo dữ liệu của từng người chơi luôn sắp xếp tăng dần theo thời gian
    for (int i = 0; i < 10; ++i) {
        std::sort(rawMovements[i].begin(), rawMovements[i].end(),
            [](const RawMovement& a, const RawMovement& b) {
                return a.time < b.time;
            });
    }

    return true;
}

PlayerPos2D TimelineProcessor::interpolatePlayer(int playerIndex, float targetSec) const {
    const auto& movs = rawMovements[playerIndex];
    if (movs.empty()) {
        // Mặc định ở bệ đá cổ nếu không có dữ liệu
        return (champions[playerIndex].team == 100)
            ? PlayerPos2D{400.0f, 400.0f}
            : PlayerPos2D{14300.0f, 14300.0f};
    }

    auto it = std::lower_bound(movs.begin(), movs.end(), targetSec,
        [](const RawMovement& m, float t) { return m.time < t; });

    if (it == movs.begin()) {
        return { it->x, it->z };
    }
    if (it == movs.end()) {
        return { movs.back().x, movs.back().z };
    }

    const auto& prev = *std::prev(it);
    const auto& next = *it;
    float dt = next.time - prev.time;
    float alpha = (dt > 0.0001f) ? (targetSec - prev.time) / dt : 0.0f;

    return {
        prev.x + (next.x - prev.x) * alpha,
        prev.z + (next.z - prev.z) * alpha
    };
}

void TimelineProcessor::build1FPSTimeline() {
    timeline1FPS.clear();
    timeline1FPS.resize(matchDuration + 1);

    for (int sec = 0; sec <= matchDuration; ++sec) {
        timeline1FPS[sec].second = sec;
        for (int i = 0; i < 10; ++i) {
            timeline1FPS[sec].players[i] = interpolatePlayer(i, static_cast<float>(sec));
        }
    }
}

bool TimelineProcessor::export1FPSToJson(const std::string& outputJsonPath) const {
    std::filesystem::path outPath(outputJsonPath);
    if (outPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(outPath.parent_path(), ec);
    }

    json out;
    out["matchDuration"] = matchDuration;
    out["fps"] = 1;
    out["mapBounds"] = { {"min", 0.0}, {"max", 14820.0} };

    json participantsJson = json::array();
    for (const auto& c : champions) {
        participantsJson.push_back({
            {"id", c.id},
            {"team", c.team},
            {"champion", c.champName}
        });
    }
    out["participants"] = participantsJson;

    json framesJson = json::array();
    for (const auto& frame : timeline1FPS) {
        json playersJson = json::array();
        for (int i = 0; i < 10; ++i) {
            playersJson.push_back({
                {"id", i + 1},
                {"x", frame.players[i].x},
                {"z", frame.players[i].z}
            });
        }
        framesJson.push_back({
            {"second", frame.second},
            {"players", playersJson}
        });
    }
    out["frames"] = framesJson;

    std::ofstream file(outputJsonPath);
    if (!file.is_open()) {
        std::cerr << "[Loi] Khong the ghi file: " << outputJsonPath << "\n";
        return false;
    }

    file << out.dump(2);
    return true;
}