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
      this->linkName = _sdf->Get<std::string>("link_name");

    this->serviceName = "/simulation_manager/set_ball_state";
    if (_sdf->HasElement("service_name"))
      this->serviceName = _sdf->Get<std::string>("service_name");

    this->linkEntity = this->model.LinkByName(_ecm, this->linkName);
    if (this->linkEntity == gz::sim::kNullEntity)
    {
      gzerr << "[BallStateSystem] Link not found: " << this->linkName << "\n";
      return;
    }

    this->link = gz::sim::Link(this->linkEntity);

    // Abilita lettura velocità dal link (necessario per leggere v_current)
    this->link.EnableVelocityChecks(_ecm, true);

    if (!rclcpp::ok())
    {
      int argc = 0; char **argv = nullptr;
      rclcpp::init(argc, argv);
      this->ownsRclcpp = true;
    }

    this->rosNode = std::make_shared<rclcpp::Node>("ball_state_system");
    this->service =
      this->rosNode->create_service<pp_proj_interfaces::srv::SetBallState>(
        this->serviceName,
        std::bind(&BallStateSystem::OnSetBallState, this,
          std::placeholders::_1, std::placeholders::_2)
      );
    this->executor =
      std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
    this->executor->add_node(this->rosNode);
    this->spinThread = std::thread([this]() { this->executor->spin(); });

    gzmsg << "[BallStateSystem] Ready. Service: " << this->serviceName << "\n";
  }

  ~BallStateSystem() override
  {
    if (this->executor) this->executor->cancel();
    if (this->spinThread.joinable()) this->spinThread.join();
    if (this->executor && this->rosNode)
      this->executor->remove_node(this->rosNode);
    this->service.reset();
    this->rosNode.reset();
    this->executor.reset();
    if (this->ownsRclcpp && rclcpp::ok()) rclcpp::shutdown();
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
      if (phase == ResetPhase::IDLE) return;
      cmd = this->command;
    }

    const double mass = 0.0027;  // kg — deve corrispondere al SDF
    const double dt   = 0.001;   // s  — deve corrispondere a max_step_size nel SDF
    const double g    = 9.81;    // m/s²

    gz::math::Pose3d pose(cmd.x, cmd.y, cmd.z, cmd.roll, cmd.pitch, cmd.yaw);
    gz::math::Vector3d vWorld(cmd.vx, cmd.vy, cmd.vz);

    // Helper: scrive o aggiorna ExternalWorldWrenchCmd sul link
    auto setWrench = [&](double fx, double fy, double fz)
    {
      gz::msgs::Wrench w;
      w.mutable_force()->set_x(fx);
      w.mutable_force()->set_y(fy);
      w.mutable_force()->set_z(fz);
      w.mutable_torque()->set_x(0.0);
      w.mutable_torque()->set_y(0.0);
      w.mutable_torque()->set_z(0.0);
      auto* comp = _ecm.Component<gz::sim::components::ExternalWorldWrenchCmd>(
        this->linkEntity);
      if (comp)
        comp->Data() = w;
      else
        _ecm.CreateComponent(this->linkEntity,
          gz::sim::components::ExternalWorldWrenchCmd(w));
    };

    // Helper: rimuove il componente wrench dall'ECM
    auto removeWrench = [&]()
    {
      if (_ecm.Component<gz::sim::components::ExternalWorldWrenchCmd>(
            this->linkEntity))
      {
        _ecm.RemoveComponent<gz::sim::components::ExternalWorldWrenchCmd>(
          this->linkEntity);
      }
    };

    // ------------------------------------------------------------------
    // FASE 1 — APPLY_POSE  (50 step = 50 ms a 1 kHz)
    //
    // Ogni step:
    //   1. Teleport del modello in p0.
    //   2. Legge la velocità corrente del link.
    //   3. Applica una forza che AZZERA quella velocità in questo step:
    //      F_cancel = -m * v_current / dt
    //   4. Compensa la gravità per non far scendere la pallina:
    //      F_total_z += m * g
    //
    // Dopo il primo step la velocità è già ~0.
    // I 49 step successivi mantengono la pallina ferma in p0.
    // ------------------------------------------------------------------
    if (phase == ResetPhase::APPLY_POSE)
    {
      // Teleport
      _ecm.SetComponentData<gz::sim::components::WorldPoseCmd>(
        this->model.Entity(), pose);

      // Leggi velocità corrente (aggiornata dalla fisica al passo precedente)
      auto vel_opt = this->link.WorldLinearVelocity(_ecm);
      gz::math::Vector3d v_curr = vel_opt.has_value()
        ? vel_opt.value()
        : gz::math::Vector3d::Zero;

      // Forza che azzera la velocità corrente + compensa gravità
      setWrench(
        -mass * v_curr.X() / dt,
        -mass * v_curr.Y() / dt,
        -mass * v_curr.Z() / dt + mass * g
      );

      {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->poseStepsRemaining--;
        if (this->poseStepsRemaining <= 0)
          this->resetPhase = ResetPhase::APPLY_VELOCITY;
      }

      gzmsg << "[BallStateSystem] APPLY_POSE step "
            << (50 - this->poseStepsRemaining) << "/50. "
            << "v_curr=[" << v_curr.X() << ", "
                          << v_curr.Y() << ", "
                          << v_curr.Z() << "]\n";
      return;
    }

    // ------------------------------------------------------------------
    // FASE 2 — APPLY_VELOCITY  (1 step impulsivo)
    //
    // La velocità corrente è ~0 dopo APPLY_POSE.
    // Calcola il delta da applicare:
    //   v_delta = v_desired - v_current  (≈ v_desired)
    //   F = m * v_delta / dt + m * g    (impulso + compensazione gravità)
    //
    // In questo modo la velocità finale è esattamente v_desired
    // indipendentemente da eventuali residui numerici.
    // ------------------------------------------------------------------
    if (phase == ResetPhase::APPLY_VELOCITY)
    {
      auto vel_opt = this->link.WorldLinearVelocity(_ecm);
      gz::math::Vector3d v_curr = vel_opt.has_value()
        ? vel_opt.value()
        : gz::math::Vector3d::Zero;

      gz::math::Vector3d v_delta = vWorld - v_curr;

      setWrench(
        mass * v_delta.X() / dt,
        mass * v_delta.Y() / dt,
        mass * v_delta.Z() / dt + mass * g
      );

      {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->velocityStepsRemaining--;
        if (this->velocityStepsRemaining <= 0)
          this->resetPhase = ResetPhase::CLEAR_WRENCH;
      }
servizio ROS2
      gzmsg << "[BallStateSystem] APPLY_VELOCITY impulse. "
            << "v_desired=[" << vWorld.X()  << ", " << vWorld.Y()  << ", " << vWorld.Z()  << "], "
            << "v_curr=["   << v_curr.X()  << ", " << v_curr.Y()  << ", " << v_curr.Z()  << "], "
            << "v_delta=["  << v_delta.X() << ", " << v_delta.Y() << ", " << v_delta.Z() << "]\n";
      return;
    }

    // ------------------------------------------------------------------
    // FASE 3 — CLEAR_WRENCH  (1 step)
    //
    // Rimuove il componente wrench dall'ECM.
    // DartSim non applicherà nessuna forza nei step successivi.
    // ------------------------------------------------------------------
    if (phase == ResetPhase::CLEAR_WRENCH)
    {
      removeWrench();

      {
        std::lock_guard<std::mutex> lock(this->mutex);
        this->resetPhase = ResetPhase::IDLE;
      }

      gzmsg << "[BallStateSystem] Wrench removed. Ball in free flight.\n";
      return;
    }
  }

private:
  struct BallCommand
  {
    double x{0.0}, y{0.0}, z{0.0};
    double roll{0.0}, pitch{0.0}, yaw{0.0};
    double vx{0.0}, vy{0.0}, vz{0.0};
    double wx{0.0}, wy{0.0}, wz{0.0};
  };

  enum class ResetPhase { IDLE, APPLY_POSE, APPLY_VELOCITY, CLEAR_WRENCH };

  void OnSetBallState(
    const std::shared_ptr<pp_proj_interfaces::srv::SetBallState::Request> request,
    std::shared_ptr<pp_proj_interfaces::srv::SetBallState::Response> response)
  {
    BallCommand cmd;
    cmd.x  = request->pose.position.x;
    cmd.y  = request->pose.position.y;
    cmd.z  = request->pose.position.z;

    gz::math::Quaterniond q(
      request->pose.orientation.w,
      request->pose.orientation.x,
      request->pose.orientation.y,
      request->pose.orientation.z
    );
    cmd.roll  = q.Roll();
    cmd.pitch = q.Pitch();
    cmd.yaw   = q.Yaw();

    cmd.vx = request->twist.linear.x;
    cmd.vy = request->twist.linear.y;
    cmd.vz = request->twist.linear.z;
    cmd.wx = request->twist.angular.x;
    cmd.wy = request->twist.angular.y;
    cmd.wz = request->twist.angular.z;

    {
      std::lock_guard<std::mutex> lock(this->mutex);
      this->command                = cmd;
      this->poseStepsRemaining     = 50;  // 50 ms a 1 kHz: azzera velocità e stabilizza
      this->velocityStepsRemaining = 1;   // 1 step impulsivo preciso
      this->resetPhase             = ResetPhase::APPLY_POSE;
    }

    response->success = true;
    response->message = "Ball state command queued.";
  }

  gz::sim::Model  model{gz::sim::kNullEntity};
  gz::sim::Entity linkEntity{gz::sim::kNullEntity};
  gz::sim::Link   link{gz::sim::kNullEntity};

  std::string linkName;
  std::string serviceName;

  std::shared_ptr<rclcpp::Node> rosNode;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  rclcpp::Service<pp_proj_interfaces::srv::SetBallState>::SharedPtr service;
  std::thread spinThread;

  bool ownsRclcpp{false};
  std::mutex mutex;

  ResetPhase resetPhase{ResetPhase::IDLE};
  int poseStepsRemaining{0};
  int velocityStepsRemaining{0};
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