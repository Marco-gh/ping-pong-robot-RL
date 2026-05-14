#include <mutex>
#include <memory>
#include <string>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>

#include <gz/plugin/Register.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/EntityComponentManager.hh>

#include <gz/sim/components/PoseCmd.hh>
#include <gz/sim/components/LinearVelocityCmd.hh>
#include <gz/sim/components/AngularVelocityCmd.hh>
#include <gz/sim/components/ExternalWorldWrenchCmd.hh>

#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>
#include <gz/math/Quaternion.hh>

#include <gz/msgs/wrench.pb.h>

#include "pp_proj_interfaces/srv/set_ball_state.hpp"


namespace pp_gazebo_plugins
{

class BallStateSystem:
  public gz::sim::System,
  public gz::sim::ISystemConfigure,
  public gz::sim::ISystemPreUpdate
{
public:
  BallStateSystem() = default;

  void Configure(
    const gz::sim::Entity &_entity,
    const std::shared_ptr<const sdf::Element> &_sdf,
    gz::sim::EntityComponentManager &_ecm,
    gz::sim::EventManager &) override
  {
    this->model = gz::sim::Model(_entity);

    if (!this->model.Valid(_ecm))
    {
      gzerr << "[BallStateSystem] Plugin must be attached to a model.\n";
      return;
    }

    this->linkName = "ball_link";
    if (_sdf->HasElement("link_name"))
    {
      this->linkName = _sdf->Get<std::string>("link_name");
    }

    this->serviceName = "/simulation_manager/set_ball_state";
    if (_sdf->HasElement("service_name"))
    {
      this->serviceName = _sdf->Get<std::string>("service_name");
    }

    this->linkEntity = this->model.LinkByName(_ecm, this->linkName);

    if (this->linkEntity == gz::sim::kNullEntity)
    {
      gzerr << "[BallStateSystem] Link not found: "
            << this->linkName << "\n";
      return;
    }

    this->link = gz::sim::Link(this->linkEntity);

    // Non serve per comandare la velocità, ma è utile se vuoi leggerla
    // in debug da Gazebo.
    this->link.EnableVelocityChecks(_ecm, true);

    if (!rclcpp::ok())
    {
      int argc = 0;
      char **argv = nullptr;
      rclcpp::init(argc, argv);
      this->ownsRclcpp = true;
    }

    this->rosNode = std::make_shared<rclcpp::Node>("ball_state_system");

    this->service =
      this->rosNode->create_service<pp_proj_interfaces::srv::SetBallState>(
        this->serviceName,
        std::bind(
          &BallStateSystem::OnSetBallState,
          this,
          std::placeholders::_1,
          std::placeholders::_2
        )
      );

    this->executor =
      std::make_shared<rclcpp::executors::SingleThreadedExecutor>();

    this->executor->add_node(this->rosNode);

    this->spinThread = std::thread(
      [this]()
      {
        this->executor->spin();
      }
    );

    gzmsg << "[BallStateSystem] Ready. Service: "
          << this->serviceName << "\n";
  }

  ~BallStateSystem() override
  {
    if (this->executor)
    {
      this->executor->cancel();
    }

    if (this->spinThread.joinable())
    {
      this->spinThread.join();
    }

    if (this->executor && this->rosNode)
    {
      this->executor->remove_node(this->rosNode);
    }

    this->service.reset();
    this->rosNode.reset();
    this->executor.reset();

    if (this->ownsRclcpp && rclcpp::ok())
    {
      rclcpp::shutdown();
    }
  }

  void PreUpdate(
    const gz::sim::UpdateInfo &,
    gz::sim::EntityComponentManager &_ecm) override
  {
    ResetPhase phase;
    BallCommand cmd;

    {
      std::lock_guard<std::mutex> lock(this->mutex);

      phase = this->resetPhase;

      if (phase == ResetPhase::IDLE)
      {
        return;
      }

      cmd = this->command;
    }

    const gz::math::Pose3d pose(
      cmd.x,
      cmd.y,
      cmd.z,
      cmd.roll,
      cmd.pitch,
      cmd.yaw
    );

    const gz::math::Vector3d linearVel(
      cmd.vx,
      cmd.vy,
      cmd.vz
    );

    const gz::math::Vector3d angularVel(
      cmd.wx,
      cmd.wy,
      cmd.wz
    );

    // ================================================================
    // FASE 1 — HOLD_ZERO
    //
    // Per alcuni step:
    // - porta la pallina in p0;
    // - impone velocità lineare zero;
    // - impone velocità angolare zero;
    // - rimuove eventuali wrench residue.
    //
    // Nessuna forza impulsiva viene applicata.
    // ================================================================
    if (phase == ResetPhase::HOLD_ZERO)
    {
      this->SetWorldPoseCmd(_ecm, pose);
      this->SetLinearVelocityCmd(_ecm, gz::math::Vector3d::Zero);
      this->SetAngularVelocityCmd(_ecm, gz::math::Vector3d::Zero);
      this->RemoveExternalWrenchCmd(_ecm);

      bool goToLaunch = false;
      int remaining = 0;

      {
        std::lock_guard<std::mutex> lock(this->mutex);

        this->holdStepsRemaining--;
        remaining = this->holdStepsRemaining;

        if (this->holdStepsRemaining <= 0)
        {
          this->resetPhase = ResetPhase::APPLY_LAUNCH;
          goToLaunch = true;
        }
      }

      if (goToLaunch)
      {
        gzmsg << "[BallStateSystem] HOLD_ZERO done. Applying launch velocity next step.\n";
      }

      return;
    }

    // ================================================================
    // FASE 2 — APPLY_LAUNCH
    //
    // In un solo step:
    // - mantiene la posa p0;
    // - impone la velocità desiderata v0;
    // - impone la velocità angolare richiesta, di solito zero.
    //
    // Anche qui: nessuna forza, nessun impulso.
    // ================================================================
    if (phase == ResetPhase::APPLY_LAUNCH)
    {
      this->SetWorldPoseCmd(_ecm, pose);
      this->SetLinearVelocityCmd(_ecm, linearVel);
      this->SetAngularVelocityCmd(_ecm, angularVel);
      this->RemoveExternalWrenchCmd(_ecm);

      {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->resetPhase = ResetPhase::CLEAR_COMMANDS;
      }

      gzmsg << "[BallStateSystem] Launch command applied. "
            << "pose=[" << cmd.x << ", " << cmd.y << ", " << cmd.z << "], "
            << "v=[" << cmd.vx << ", " << cmd.vy << ", " << cmd.vz << "], "
            << "w=[" << cmd.wx << ", " << cmd.wy << ", " << cmd.wz << "]\n";

      return;
    }

    // ================================================================
    // FASE 3 — CLEAR_COMMANDS
    //
    // Rimuove i comandi temporanei.
    // Da qui in poi la pallina è in volo libero sotto la fisica.
    // ================================================================
    if (phase == ResetPhase::CLEAR_COMMANDS)
    {
      this->RemoveWorldPoseCmd(_ecm);
      this->RemoveLinearVelocityCmd(_ecm);
      this->RemoveAngularVelocityCmd(_ecm);
      this->RemoveExternalWrenchCmd(_ecm);

      {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->resetPhase = ResetPhase::IDLE;
      }

      gzmsg << "[BallStateSystem] Reset complete. Ball in free flight.\n";
      return;
    }
  }

private:
  struct BallCommand
  {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    double roll{0.0};
    double pitch{0.0};
    double yaw{0.0};

    double vx{0.0};
    double vy{0.0};
    double vz{0.0};

    double wx{0.0};
    double wy{0.0};
    double wz{0.0};
  };

  enum class ResetPhase
  {
    IDLE,
    HOLD_ZERO,
    APPLY_LAUNCH,
    CLEAR_COMMANDS
  };

  void OnSetBallState(
    const std::shared_ptr<pp_proj_interfaces::srv::SetBallState::Request> request,
    std::shared_ptr<pp_proj_interfaces::srv::SetBallState::Response> response)
  {
    BallCommand cmd;

    cmd.x = request->pose.position.x;
    cmd.y = request->pose.position.y;
    cmd.z = request->pose.position.z;

    gz::math::Quaterniond q(
      request->pose.orientation.w,
      request->pose.orientation.x,
      request->pose.orientation.y,
      request->pose.orientation.z
    );

    cmd.roll = q.Roll();
    cmd.pitch = q.Pitch();
    cmd.yaw = q.Yaw();

    cmd.vx = request->twist.linear.x;
    cmd.vy = request->twist.linear.y;
    cmd.vz = request->twist.linear.z;

    cmd.wx = request->twist.angular.x;
    cmd.wy = request->twist.angular.y;
    cmd.wz = request->twist.angular.z;

    {
      std::lock_guard<std::mutex> lock(this->mutex);

      this->command = cmd;

      // Pochi step bastano. Non serve tenere ferma la pallina 50 ms.
      // Se max_step_size = 0.001, 5 step = 5 ms.
      this->holdStepsRemaining = 5;

      this->resetPhase = ResetPhase::HOLD_ZERO;
    }

    response->success = true;
    response->message = "Ball state command queued.";
  }

  // ================================================================
  // Component helpers
  // ================================================================

  void SetWorldPoseCmd(
    gz::sim::EntityComponentManager &_ecm,
    const gz::math::Pose3d &_pose)
  {
    auto *comp =
      _ecm.Component<gz::sim::components::WorldPoseCmd>(
        this->model.Entity()
      );

    if (comp)
    {
      comp->Data() = _pose;
    }
    else
    {
      _ecm.CreateComponent(
        this->model.Entity(),
        gz::sim::components::WorldPoseCmd(_pose)
      );
    }
  }

  void RemoveWorldPoseCmd(
    gz::sim::EntityComponentManager &_ecm)
  {
    if (_ecm.Component<gz::sim::components::WorldPoseCmd>(
          this->model.Entity()))
    {
      _ecm.RemoveComponent<gz::sim::components::WorldPoseCmd>(
        this->model.Entity());
    }
  }

  void SetLinearVelocityCmd(
    gz::sim::EntityComponentManager &_ecm,
    const gz::math::Vector3d &_vel)
  {
    auto *comp =
      _ecm.Component<gz::sim::components::LinearVelocityCmd>(
        this->linkEntity
      );

    if (comp)
    {
      comp->Data() = _vel;
    }
    else
    {
      _ecm.CreateComponent(
        this->linkEntity,
        gz::sim::components::LinearVelocityCmd(_vel)
      );
    }
  }

  void RemoveLinearVelocityCmd(
    gz::sim::EntityComponentManager &_ecm)
  {
    if (_ecm.Component<gz::sim::components::LinearVelocityCmd>(
          this->linkEntity))
    {
      _ecm.RemoveComponent<gz::sim::components::LinearVelocityCmd>(
        this->linkEntity);
    }
  }

  void SetAngularVelocityCmd(
    gz::sim::EntityComponentManager &_ecm,
    const gz::math::Vector3d &_vel)
  {
    auto *comp =
      _ecm.Component<gz::sim::components::AngularVelocityCmd>(
        this->linkEntity
      );

    if (comp)
    {
      comp->Data() = _vel;
    }
    else
    {
      _ecm.CreateComponent(
        this->linkEntity,
        gz::sim::components::AngularVelocityCmd(_vel)
      );
    }
  }

  void RemoveAngularVelocityCmd(
    gz::sim::EntityComponentManager &_ecm)
  {
    if (_ecm.Component<gz::sim::components::AngularVelocityCmd>(
          this->linkEntity))
    {
      _ecm.RemoveComponent<gz::sim::components::AngularVelocityCmd>(
        this->linkEntity);
    }
  }

  void RemoveExternalWrenchCmd(
    gz::sim::EntityComponentManager &_ecm)
  {
    if (_ecm.Component<gz::sim::components::ExternalWorldWrenchCmd>(
          this->linkEntity))
    {
      _ecm.RemoveComponent<gz::sim::components::ExternalWorldWrenchCmd>(
        this->linkEntity);
    }
  }

private:
  gz::sim::Model model{gz::sim::kNullEntity};
  gz::sim::Entity linkEntity{gz::sim::kNullEntity};
  gz::sim::Link link{gz::sim::kNullEntity};

  std::string linkName;
  std::string serviceName;

  std::shared_ptr<rclcpp::Node> rosNode;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  rclcpp::Service<pp_proj_interfaces::srv::SetBallState>::SharedPtr service;
  std::thread spinThread;

  bool ownsRclcpp{false};

  std::mutex mutex;

  ResetPhase resetPhase{ResetPhase::IDLE};
  int holdStepsRemaining{0};

  BallCommand command;
};

}  // namespace pp_gazebo_plugins


GZ_ADD_PLUGIN(
  pp_gazebo_plugins::BallStateSystem,
  gz::sim::System,
  pp_gazebo_plugins::BallStateSystem::ISystemConfigure,
  pp_gazebo_plugins::BallStateSystem::ISystemPreUpdate
)

GZ_ADD_PLUGIN_ALIAS(
  pp_gazebo_plugins::BallStateSystem,
  "pp_gazebo_plugins::BallStateSystem"
)