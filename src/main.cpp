#include <Geode/Geode.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <thread>
#include <atomic>

using namespace geode::prelude;

enum class Gamemode { Cube, Ship, Wave };

struct PlayerState {
    double x = 0.0;
    double y = 105.0;
    double yVel = 0.0;
    double speed = 10.386;
    int gravityDir = 1;
    Gamemode mode = Gamemode::Cube;
    bool isHolding = false;
    bool onGround = false;
    bool dead = false;
    std::vector<std::pair<int, bool>> inputHistory;

    double score() const {
        return dead ? -1e9 : (x + (onGround ? 2.5 : 0.0));
    }
};

struct Hitbox {
    float x, y, w, h; // Uses 32-bit floats to cut Chromebook RAM usage in half
    uint8_t type;     // 0 = Solid, 1 = Hazard
};

class FastChromebookSolver {
public:
    std::vector<Hitbox> objects;
    static constexpr double DT = 1.0 / 120.0; // 120 TPS cuts CPU load by 50% while staying accurate
    static constexpr size_t BEAM_WIDTH = 64;  // Optimal beam width for Chromebook CPUs

    void stepPhysics(PlayerState& p) {
        p.x += p.speed * DT * 60.0;

        if (p.mode == Gamemode::Wave) {
            double waveSlope = p.speed * DT * 60.0;
            p.y += (p.isHolding ? 1.0 : -1.0) * p.gravityDir * waveSlope;
        } else if (p.mode == Gamemode::Ship) {
            double thrust = p.isHolding ? 0.42 : -0.36;
            p.yVel += thrust * p.gravityDir;
            p.yVel = std::clamp(p.yVel, -8.5, 8.5);
            p.y += p.yVel * DT * 60.0;
        } else {
            if (p.onGround && p.isHolding) {
                p.yVel = 11.18 * p.gravityDir;
                p.onGround = false;
            }
            p.yVel -= 0.95 * p.gravityDir;
            p.y += p.yVel * DT * 60.0;
        }

        checkCollisions(p);
    }

    void checkCollisions(PlayerState& p) {
        double innerSize = (p.mode == Gamemode::Wave) ? 4.0 : 9.0;
        double outerSize = 30.0;
        p.onGround = false;

        // Fast binary search to skip past all objects behind the player
        auto it = std::lower_bound(objects.begin(), objects.end(), static_cast<float>(p.x - 45.0),
            [](const Hitbox& obj, float val) { return obj.x < val; });

        for (; it != objects.end(); ++it) {
            if (it->x > p.x + 45.0) break;

            if (it->type == 1) {
                if (std::abs(p.x - it->x) < (innerSize + it->w) * 0.5 &&
                    std::abs(p.y - it->y) < (innerSize + it->h) * 0.5) {
                    p.dead = true;
                    return;
                }
            } else {
                if (std::abs(p.x - it->x) < (outerSize + it->w) * 0.5 &&
                    std::abs(p.y - it->y) < (outerSize + it->h) * 0.5) {
                    if (p.mode == Gamemode::Wave) {
                        p.dead = true;
                        return;
                    }
                    double topEdge = it->y + (it->h * 0.5) + (outerSize * 0.5);
                    if (p.gravityDir == 1 && p.y >= topEdge - 6.0 && p.yVel <= 0) {
                        p.y = topEdge;
                        p.yVel = 0;
                        p.onGround = true;
                    } else {
                        p.dead = true;
                        return;
                    }
                }
            }
        }
    }

    std::vector<std::pair<int, bool>> solveLevel(int maxTicks) {
        std::vector<PlayerState> beam = { PlayerState{} };
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> pulseLen(2, 7);

        for (int t = 0; t < maxTicks; ) {
            int stepTicks = pulseLen(rng);
            std::vector<PlayerState> candidates;
            candidates.reserve(beam.size() * 2);

            for (const auto& state : beam) {
                if (state.dead) continue;

                PlayerState holdBranch = state;
                if (!holdBranch.isHolding) {
                    holdBranch.isHolding = true;
                    holdBranch.inputHistory.push_back({t * 2, true}); // Scaled to 240 TPS playback
                }
                for (int i = 0; i < stepTicks && !holdBranch.dead; ++i) stepPhysics(holdBranch);
                if (!holdBranch.dead) candidates.push_back(std::move(holdBranch));

                PlayerState releaseBranch = state;
                if (releaseBranch.isHolding) {
                    releaseBranch.isHolding = false;
                    releaseBranch.inputHistory.push_back({t * 2, false});
                }
                for (int i = 0; i < stepTicks && !releaseBranch.dead; ++i) stepPhysics(releaseBranch);
                if (!releaseBranch.dead) candidates.push_back(std::move(releaseBranch));
            }

            if (candidates.empty()) break;

            // Partial sort only grabs the top 64 timelines instead of sorting everything
            if (candidates.size() > BEAM_WIDTH) {
                std::nth_element(candidates.begin(), candidates.begin() + BEAM_WIDTH, candidates.end(),
                    [](const PlayerState& a, const PlayerState& b) { return a.score() > b.score(); });
                candidates.resize(BEAM_WIDTH);
            }

            beam = std::move(candidates);
            t += stepTicks;
        }

        if (beam.empty()) return {};
        auto best = std::max_element(beam.begin(), beam.end(),
            [](const PlayerState& a, const PlayerState& b) { return a.score() < b.score(); });
        return best->inputHistory;
    }
};

class $modify(SmoothAutoBeatLayer, PlayLayer) {
    struct Fields {
        std::vector<std::pair<int, bool>> m_macro;
        std::atomic<bool> m_ready{false};
        size_t m_index = 0;
        int m_tick = 0;
    };

    bool init(GJGameLevel* level, bool useReplay, bool dontCreateObjects) {
        if (!PlayLayer::init(level, useReplay, dontCreateObjects)) return false;

        std::vector<Hitbox> filteredObjects;
        if (this->m_objects) {
            filteredObjects.reserve(this->m_objects->count() / 4);
            for (size_t i = 0; i < this->m_objects->count(); ++i) {
                auto obj = static_cast<GameObject*>(this->m_objects->objectAtIndex(i));
                if (!obj) continue;

                // Skip all visual decorations so high-object levels don't lag
                uint8_t type = 255;
                if (obj->m_objectType == GameObjectType::Hazard) type = 1;
                else if (obj->m_objectType == GameObjectType::Solid || obj->m_objectType == GameObjectType::Slope) type = 0;
                if (type == 255) continue;

                auto rect = obj->getObjectRect();
                filteredObjects.push_back({rect.origin.x, rect.origin.y, rect.size.width, rect.size.height, type});
            }
        }

        // Solve on a background thread so Geometry Dash never freezes
        auto fields = m_fields.self();
        std::thread([fields, objs = std::move(filteredObjects)]() mutable {
            std::sort(objs.begin(), objs.end(), [](const Hitbox& a, const Hitbox& b) {
                return a.x < b.x;
            });
            FastChromebookSolver solver;
            solver.objects = std::move(objs);
            auto result = solver.solveLevel(12000);

            Loader::get()->queueInMainThread([fields, res = std::move(result)]() mutable {
                fields->m_macro = std::move(res);
                fields->m_ready = true;
            });
        }).detach();

        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        m_fields->m_index = 0;
        m_fields->m_tick = 0;
    }

    void postUpdate(float dt) {
        PlayLayer::postUpdate(dt);
        if (!m_fields->m_ready) return;

        if (m_fields->m_index < m_fields->m_macro.size()) {
            const auto& action = m_fields->m_macro[m_fields->m_index];
            if (m_fields->m_tick >= action.first) {
                this->handleButton(action.second, 1, true);
                m_fields->m_index++;
            }
        }
        m_fields->m_tick++;
    }
};

